"""Bayesian fits of the parametric multi-state models of states seen only
at visits (panel data).

``ParametricPanelMultiState.fit_bayes(x, s, i, transitions=...,
priors=...)`` and its regression come here. Where every move's time is
known, the likelihood is a product of one factor per transition and each
transition has its own posterior (:mod:`surpyval.multistate.bayes`). At
visits a gap's factor is a transition probability, in which every hazard
appears, so there is one posterior over every transition's parameters at
once. Its likelihood is the one ``fit`` maximises, read from the fitted
model's likelihood region (:class:`surpyval.bayes.region.RegionTarget`).

Which parameters may go without a prior
---------------------------------------
Visits can leave a rate undetermined upwards as well as downwards: a
transition that nothing seen requires is as well explained by a rate of
0, and a state passed through or come back to unseen by a rate without
end. The likelihood then tends to a positive constant, and a prior flat
on the log of that rate leaves a posterior with no finite mass. So every
baseline parameter needs a proper prior, with one exception, where the
posterior is proven to be proper: the rate of an Exponential transition
``a -> b`` when

(a) some gap cannot be explained without that move (every allowed path
    between the two states seen uses it), so that the gap's factor is at
    most ``rate * length`` and the likelihood falls to 0 with the rate;
(b) ``a`` cannot be come back to once left, and some unit was seen in
    ``a`` at two visits running, so that it never left and the gap's
    factor is at most ``exp(-rate * length)``;
(c) every row is a visit of a single known state (no exactly timed move
    and no censoring code), so that every other factor is a probability,
    at most 1; and
(d) a regression's coefficients have normal priors (the default).

With several such rates the likelihood is at most the smallest of the
bounds in (a) times the product of those in (b), which has a finite
integral over the logs of the rates together, times a factor linear in
the coefficients' size, whose normal priors have every moment.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval.bayes.prior import (
    MultivariateNormal,
    NormalOnScale,
    PriorSpec,
)
from surpyval.bayes.region import RegionTarget
from surpyval.bayes.regression import coefficient_priors
from surpyval.bayes.result import BayesianResult, fit_target
from surpyval.bayes.target import register_adapter, register_target
from surpyval.multistate.bayes import (
    StatePredictions,
    StateRegressionPredictions,
)
from surpyval.serialisation import require_model_tag
from surpyval.utils.validation import check_alpha_ci
from surpyval.utils.warnings import ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

#: The posterior's points behind a prediction: the first of the Laplace
#: draws (a Sobol sequence, whose first power of two is spread as evenly
#: as the whole) with their weights, or as many draws, with a fixed seed,
#: where a grid holds more than ``_MOST``.
DRAWS = 1024
_MOST = 4096
SEED = 20261225
#: The accuracy of a prediction's grid at one draw (the fitted model's is
#: 1e-8): far below the error of an average over the draws. Next to a
#: hazard infinite at 0 (a Weibull shape below 1) the fine rule would put
#: tens of thousands of nodes, solved again for every draw.
SOLVER_TOL = 1e-6
#: The regressions whose coefficients multiply a hazard or a time (no
#: unit but the covariate's), which have a default prior.
_UNITLESS = (
    "Proportional Hazard",
    "Accelerated Failure Time",
    "Proportional Odds",
)


@register_target
class PanelTarget(RegionTarget):
    """The parametric panel multi-state models' side of a Bayesian fit
    (:class:`~surpyval.bayes.region.RegionTarget`): the fitted model's
    own likelihood region, over every transition's parameters.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.multistate import ParametricPanelMultiState
    >>> from surpyval.multistate.panel_bayes import PanelTarget
    >>> mle = ParametricPanelMultiState.fit(
    ...     x=[0, 1, 2, 0, 1, 2], s=["ok", "ok", "worn", "ok", "worn",
    ...     "worn"], i=[1, 1, 1, 2, 2, 2], transitions=[("ok", "worn")],
    ...     dist=sp.Exponential)
    >>> target = PanelTarget(mle)
    >>> target.names, target.unit_name
    (['ok -> worn: failure_rate'], 'unit')
    """

    tag = "panel_multistate"
    unit_name = "unit"
    laplace_only = True
    grid_words = "method='grid' (some minutes)"

    def __init__(self, mle: Any) -> None:
        from surpyval.multistate._bounds import likelihood_region, run_off

        self.regression = bool(mle._regression)
        kind = "regression" if self.regression else "model"
        # (a parameter the estimates leave undetermined by the data, an
        # aliased coefficient, is refused before this: ``fit``)
        super().__init__(
            mle,
            likelihood_region(mle),
            family=f"multi-state {kind} of states seen at visits",
            dist_name=type(mle).__name__,
            data=mle._panel,
        )
        self.lik = mle._panel_likelihood()
        self.tm = mle.transitions
        self.run_off = run_off(mle)
        #: Each transition's part of the parameters: ``(models' positions,
        #: names of its own)``.
        self.parts: dict = {}
        start = 0
        for pair, m in zip(self.tm.transitions, mle._models()):
            own = list(m.covariance_names)
            self.parts[pair] = (slice(start, start + len(own)), own, m)
            start += len(own)

    # -- the likelihood ------------------------------------------------------
    def covariance(self) -> npt.NDArray:
        return np.asarray(self.mle.covariance(), dtype=float)

    def mle_interval(self, name: str, alpha_ci: float) -> tuple | None:
        from scipy.stats import norm

        i = self.names.index(name)
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                se = float(np.sqrt(self.covariance()[i, i]))
        except (ValueError, AttributeError):
            return None
        est = float(self._estimates[i])
        if not (np.isfinite(se) and se > 0):
            return None
        z = float(norm.ppf(1 - alpha_ci / 2))
        if self.bounds[i] == (0, None):
            if not est > 0:
                return None
            w = float(np.exp(z * se / est))
            return est / w, est * w
        return est - z * se, est + z * se

    def auto_method(self, bound: Any) -> str:
        # (one likelihood a millisecond or more: the grid's hundreds of
        # points in one parameter, not its tens of thousands in two)
        return "grid" if bound.d == 1 else "laplace"

    def log_lik_of_draws(self, theta: npt.NDArray) -> npt.NDArray:
        """The log-likelihood at rows of parameters, a piece of them at a
        time (on the clock going forward, whose grid is one for all of
        them): :meth:`log_lik`, to rounding. A row of which a hazard is not
        a number is asked alone."""
        from surpyval.multistate._bounds import rebuild
        from surpyval.multistate._draws import in_pieces

        theta = np.atleast_2d(np.asarray(theta, dtype=float))
        if self.mle.clock != "forward":
            return self.log_lik(theta)
        models = self.mle._models()
        out = []
        for piece in in_pieces(list(theta), self.lik.size()):
            try:
                with ignoring_warnings(), np.errstate(all="ignore"):
                    many = [rebuild(models, row) for row in piece]
                    values = -self.lik.neg_ll_of(many)
            except (ValueError, FloatingPointError, ZeroDivisionError):
                # (one of them is refused: which, each says alone)
                values = np.full(len(piece), np.nan)
            alone = np.flatnonzero(np.isnan(values))
            if alone.size:
                values[alone] = self.log_lik(np.array(piece)[alone])
            out.append(values)
        return np.concatenate(out)

    def unit_log_lik(self, theta: npt.NDArray) -> npt.NDArray:
        """Each distinct unit's visits' log-likelihood at rows of
        parameters."""
        from surpyval.multistate._bounds import rebuild

        models = self.mle._models()
        out = []
        with ignoring_warnings(), np.errstate(all="ignore"):
            for row in np.atleast_2d(np.asarray(theta, dtype=float)):
                out.append(self.lik.unit_log_lik(rebuild(models, row)))
        values = np.array(out)
        return np.where(np.isnan(values), -np.inf, values)

    def unit_counts(self) -> npt.NDArray:
        return np.asarray(self.lik.unit_counts(), dtype=float)

    def with_params(self, theta: npt.NDArray) -> Any:
        """The multi-state model at a full parameter vector: it predicts,
        and has no fit (no covariance)."""
        from surpyval.multistate._bounds import at_params

        return at_params(self.mle, np.asarray(theta, dtype=float))

    # -- priors --------------------------------------------------------------
    def coefficients(self) -> dict[str, int]:
        """The coefficients that have a default prior: ``{name: its
        column of Z}``."""
        out: dict = {}
        for s, own, m in self.parts.values():
            if getattr(m, "kind", None) not in _UNITLESS:
                continue
            k_dist = int(m.k_dist)
            for j in range(len(own) - k_dist):
                out[self.names[s.start + k_dist + j]] = j
        return out

    def default_priors(self, spec: Any, fixed: dict) -> dict:
        """``Normal(0, 2.5 / sd)`` on each regression coefficient given
        none, ``sd`` its covariate's standard deviation over the gaps
        between visits."""
        if not self.regression:
            return {}
        Z = self.data.Z[self.data.intervals() - 1]
        out: dict = coefficient_priors(
            self.coefficients(), np.std(Z, axis=0), spec, fixed
        )
        return out

    def _why_not_flat(self, name: str, bound: Any) -> str | None:
        """Why the posterior is not known to be proper with ``name``
        flat; ``None`` where it is (the module's conditions)."""
        from surpyval.multistate._bounds import zero_at
        from surpyval.multistate._panel_likelihood import _PANEL

        i = self.names.index(name)
        h = next(
            h
            for h, (s, _, _) in enumerate(self.parts.values())
            if s.start <= i < s.stop
        )
        s, _, m = list(self.parts.values())[h]
        rate = zero_at(m)
        if (
            rate is None
            or i != s.start + rate
            or (
                self.regression
                and getattr(m, "kind", None) not in _UNITLESS[:2]
            )
        ):
            return "only the rate of an Exponential transition can go without"
        p = self.data
        a = int(self.tm.from_index()[h])
        frm, to = self.tm.from_index(), self.tm.to_index()
        named = [str(v) for v in self.tm.transitions[h]]
        if self._reaches(frm, to, a, a):
            return (
                f"a unit can come back to {named[0]!r}, so an exchange too "
                "fast to see explains the visits however fast it is"
            )
        ends = p.intervals()
        if np.any(np.asarray(p.kind)[ends] != _PANEL) or np.any(
            p.obs.sum(axis=1) != 1
        ):
            return (
                "with exactly timed moves or censoring codes the posterior "
                "is not known to be proper"
            )
        seen = np.argmax(p.obs, axis=1)
        before, after = seen[ends - 1], seen[ends]
        keep = np.arange(len(frm)) != h
        needed = any(
            u != v and not self._reaches(frm[keep], to[keep], u, v)
            for u, v in set(zip(before.tolist(), after.tolist()))
        )
        if not needed:
            return (
                "nothing seen needs this move, so a rate of 0 explains the "
                "visits too"
            )
        if not np.any((before == a) & (after == a)):
            return (
                f"no unit was seen in {named[0]!r} at two visits running, "
                "so a rate however high explains the visits too"
            )
        single = bound.spec.single
        joint = {
            n
            for j in bound.spec.joint
            if isinstance(j, MultivariateNormal)
            for n in (j.names or [])
        }
        for part, own, model in self.parts.values():
            k_dist = int(getattr(model, "k_dist", len(own)))
            for n in self.names[part.start + k_dist : part.stop]:
                if n in bound.fixed or n in joint:
                    continue
                if not isinstance(single.get(n), NormalOnScale):
                    return f"the coefficient {n!r} has no normal prior"
        return None

    @staticmethod
    def _reaches(frm: Any, to: Any, a: int, b: int) -> bool:
        """Whether some path of at least one move goes from ``a`` to
        ``b``."""
        seen: set = set()
        stack = [a]
        while stack:
            v = stack.pop()
            for w in np.asarray(to)[np.asarray(frm) == v].tolist():
                if w == b:
                    return True
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        return False

    def example_prior(self, name: str) -> str:
        for pair, (s, own, _) in self.parts.items():
            i = self.names.index(name)
            if s.start <= i < s.stop:
                return (
                    f"priors={{{pair!r}: {{{own[i - s.start]!r}: "
                    "surpyval.prior.between(low, high)}}"
                )
        raise KeyError(name)

    def check_flat(self, bound: Any) -> None:
        """Refuse a baseline parameter without a proper prior, unless the
        posterior is proven to be proper without one (see the module's
        description)."""
        why: dict = {}
        for name in bound.improper_names:
            reason = self._why_not_flat(name, bound)
            if reason is not None:
                why.setdefault(reason, []).append(name)
        if not why:
            return
        names = [n for group in why.values() for n in group]
        gone = [
            self.tm.transition_names()[h]
            for h in self.run_off
            if any(
                n in names for n in self.names[list(self.parts.values())[h][0]]
            )
        ]
        off = (
            " (The maximum-likelihood fit has none for it either: the "
            f"hazard of {', '.join(gone)} runs to 0.)"
            if gone
            else ""
        )
        raise ValueError(
            "The visits do not make sure of a posterior with a finite mass "
            f"for {', '.join(names)} without a proper prior: "
            + "; ".join(
                f"{reason} ({', '.join(group)})"
                for reason, group in why.items()
            )
            + f".{off} Give each a prior from what is known, for example "
            f"{self.example_prior(names[0])}; one set without a transition "
            "(priors={'beta': ...}) is for every transition."
        )

    # -- words ---------------------------------------------------------------
    def describe_data(self) -> str:
        p = self.data
        units = int(np.unique(p.unit).size)
        return (
            f"{units} units seen at {p.x.size} visits, "
            f"{self.tm.n_transitions} transitions, {self.mle.clock} clock"
        )

    def same_data(self, other: Any) -> bool:
        a, b = self.data, other.data
        return all(
            np.array_equal(getattr(a, k), getattr(b, k))
            for k in ("x", "unit", "obs", "kind", "Z")
        )

    def to_dict(self) -> dict:
        return {"target": self.tag, "mle": self.mle.to_dict()}

    @classmethod
    def from_dict(cls, d: dict) -> PanelTarget:
        import surpyval

        with ignoring_warnings():
            return cls(surpyval.from_dict(d["mle"]))


def _is_panel_fit(model: Any) -> bool:
    return (
        getattr(model, "_panel", None) is not None
        and hasattr(model, "_regression")
        and hasattr(model, "_joint")
    )


register_adapter(_is_panel_fit, PanelTarget)


def panel_priors(priors: Any, target: PanelTarget) -> Any:
    """``priors`` as ``fit_bayes`` takes them, under the target's names:
    one set for every transition (``{"beta": ...}``), a set a transition
    (``{(from, to): {...}}``), or priors already under the joint names
    (``{"ok -> worn: beta": ...}``, an earlier fit's ``as_prior()``)."""
    from surpyval.univariate.competing_risks.parametric.bayes import (
        split_priors,
    )

    if priors is None:
        return None
    if isinstance(priors, Mapping) and priors:
        if all(k in target.names for k in priors):
            return dict(priors)
    elif not isinstance(priors, Mapping):
        spec = PriorSpec.parse(priors)
        known = set(target.names)
        used = set(spec.single) | {
            n for j in spec.joint for n in (j.names or [])
        }
        if used <= known and all(
            j.names is not None or j.is_likelihood for j in spec.joint
        ):
            return spec
    single: dict = {}
    joint: list = []
    names = [n for _, own, _ in target.parts.values() for n in own]
    for pair, own_priors in split_priors(priors, list(target.parts)).items():
        if own_priors is None:
            continue
        s, own, _ = target.parts[pair]
        spec = PriorSpec.parse(own_priors)
        for name, value in spec.single.items():
            if name not in own:
                if own_priors is priors and name in names:
                    # (one set for every transition, whose distributions
                    # differ: a parameter this one does not have)
                    continue
                raise ValueError(
                    f"The transition {pair!r} has no parameter {name!r}; "
                    f"its parameters are {', '.join(own)}."
                )
            single[target.names[s.start + own.index(name)]] = value
        for j in spec.joint:
            if not isinstance(j, MultivariateNormal) or not set(
                j.names or [""]
            ) <= set(own):
                raise ValueError(
                    f"The joint prior on the transition {pair!r} "
                    f"({type(j).__name__}) is not taken here: the "
                    "transitions share one posterior. State what is known "
                    f"about its parameters ({', '.join(own)}) one at a "
                    "time, as an earlier fit's estimates "
                    "(surpyval.prior.from_model(fit) of the same "
                    "distribution), or, for an earlier panel fit's data, "
                    "give surpyval.prior.from_fit(earlier_model) as the "
                    "whole of priors."
                )
            own_names = list(j.names or [])
            named = target.tm.transition_names()[
                list(target.parts).index(pair)
            ]
            joint.append(
                MultivariateNormal(
                    [target.names[s.start + own.index(n)] for n in own_names],
                    j.mean,
                    j.cov,
                    f"{named}: {j.describe()}",
                )
            )
    return PriorSpec(single, joint)


@names_its_missing_bounds
class BayesianPanelMultiState(StatePredictions, BayesianResult):
    """
    A Bayesian parametric multi-state model fitted to states seen at
    visits (``ParametricPanelMultiState.fit_bayes``): one posterior over
    every transition's parameters.

    The state occupation probabilities, the transition probabilities and
    the expected time in a state are the posterior means over the
    posterior's points; their credible intervals (``occupancy_cri``,
    ``length_of_stay_cri``) its quantiles. ``function_cri`` gives an
    interval for any other function of the model.

    Attributes
    ----------
    params : numpy.ndarray
        The posterior medians, named by ``parameter_names`` (``"ok ->
        worn: beta"``).
    posterior : Posterior
        The posterior's points.
    transitions : TransitionMatrix
        The states and the allowed transitions.
    mle : ParametricPanelMultiState
        The maximum-likelihood fit to the same visits.
    diagnostics : dict
        How the posterior was computed, and its checks against the exact
        posterior. A Laplace fit is drawn twice: ``pareto_k`` and
        ``shift`` are of the first set of draws (from the normal at the
        posterior's peak), ``second_pareto_k`` and ``ess`` of the second,
        which are the draws in ``posterior`` and behind every interval;
        ``draws_apart`` is how far the two differ, as a share of an
        interval's width.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.multistate import ParametricPanelMultiState
    >>> model = ParametricPanelMultiState.fit_bayes(
    ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2, 4],
    ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn", "ok",
    ...        "worn", "failed", "ok", "ok", "worn", "ok", "ok", "worn"],
    ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
    ...     transitions=[("ok", "worn"), ("worn", "failed")],
    ...     dist=sp.Exponential,
    ...     priors={"failure_rate": sp.prior.between(0.05, 2)})
    >>> lo, hi = model.occupancy_cri(2.0, "worn")
    >>> bool(0 < lo < model.occupancy(2.0, "worn") < hi < 1)
    True
    >>> lo, hi = model.param_cri(("ok", "worn"), "failure_rate")
    >>> bool(0 < lo < hi)
    True
    """

    model_tag = "BayesianPanelMultiState"

    def __init__(
        self,
        target: Any,
        posterior: Any,
        priors: PriorSpec,
        default_priors: dict[str, str],
        diagnostics: dict,
    ) -> None:
        super().__init__(
            target, posterior, priors, default_priors, diagnostics
        )
        self.transitions = self.mle.transitions
        self.clock = self.mle.clock
        self._cache: dict = {}
        self._joint: tuple | None = None
        self._solved: Any = None

    # -- joint draws ---------------------------------------------------------
    def _draw_models(self) -> list:
        if self._joint is None:
            from surpyval.multistate._bounds import rebuild

            points, w = self._points()
            if self.posterior.kind == "laplace":
                points, w = points[:DRAWS], w[:DRAWS] / w[:DRAWS].sum()
            elif len(w) > _MOST:
                points = self.posterior.draws(DRAWS, random_state=SEED)
                w = np.full(DRAWS, 1.0 / DRAWS)
            models = self.mle._models()
            with ignoring_warnings():
                built = [rebuild(models, p) for p in points]
            self._joint = (built, w)
        return self._joint[0]

    def _solver(self) -> Any:
        """The model at the posterior medians, whose grid every draw is
        solved on (the maximum-likelihood fit may be degenerate where a
        prior holds the posterior away from it)."""
        if self._solved is None:
            model = self.at_params()
            model._grid_tol = SOLVER_TOL
            model._grid_floor = SOLVER_TOL * 1e-4
            self._solved = model
        return self._solved

    def _average(self, values: npt.NDArray) -> npt.NDArray:
        self._draw_models()
        assert self._joint is not None
        w = self._joint[1]
        flat = values.reshape(len(w), -1)
        out: npt.NDArray = np.array(
            [float(np.sum(w * col)) for col in flat.T]
        ).reshape(values.shape[1:])
        return out

    def _quantile(self, values: npt.NDArray, level: float) -> npt.NDArray:
        from surpyval.bayes.engines.grid import weighted_quantile

        self._draw_models()
        assert self._joint is not None
        out: npt.NDArray = np.asarray(
            weighted_quantile(values, self._joint[1], level), dtype=float
        )
        return out

    # -- a transition's parameters -------------------------------------------
    def param_cri(  # type: ignore[override]
        self,
        transition: Any,
        name: Any = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """
        A credible interval for a parameter: of one transition, given as
        ``(from, to)`` and the parameter's name, or by its joint name
        alone (``"ok -> worn: beta"``, as in ``parameter_names``).
        """
        check_alpha_ci(alpha_ci)
        if name is None:
            joint = transition
        else:
            parts = self.target.parts
            if transition not in parts:
                raise ValueError(
                    f"No transition {transition!r}; the transitions are "
                    f"{list(parts)!r}."
                )
            s, own, _ = parts[transition]
            if name not in own:
                raise ValueError(
                    f"The transition {transition!r} has no parameter "
                    f"{name!r}; its parameters are {', '.join(own)}."
                )
            joint = self.target.names[s.start + own.index(name)]
        out: npt.NDArray = BayesianResult.param_cri(
            self, joint, alpha_ci=alpha_ci, bound=bound
        )
        return out

    def ppc(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: visits usually stop when a unit reaches its last
        state, so data simulated at the visits made would follow the
        units that moved later or never for too short a time, and the
        check would fail a model that is right."""
        raise ValueError(
            "A Bayesian fit to states seen at visits has no posterior "
            "predictive check: the visits a unit would have had, had it "
            "moved at another time, are not in the data. Compare models "
            "with waic() or loo(), and see model.diagnostics for the "
            "checks of the posterior itself."
        )

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_cache"] = {}
        state["_joint"] = None
        state["_solved"] = None
        return state

    @classmethod
    def from_dict(cls, model_dict: dict) -> Any:
        """Rebuild a fit from :meth:`to_dict`."""
        require_model_tag(
            model_dict,
            cls.model_tag,
            "a Bayesian multi-state fit to states seen at visits",
        )
        return super().from_dict(model_dict)


@names_its_missing_bounds
class BayesianPanelMultiStateRegression(
    StateRegressionPredictions, BayesianPanelMultiState
):
    """
    A Bayesian parametric multi-state regression fitted to states seen at
    visits (``ParametricPanelMultiStateRegression.fit_bayes``): one
    posterior over every transition's baseline and coefficients.

    As :class:`BayesianPanelMultiState`, with the predictions at one
    covariate row ``Z`` a call.

    Examples
    --------
    >>> import surpyval as sp
    >>> from surpyval.multistate import ParametricPanelMultiStateRegression
    >>> model = ParametricPanelMultiStateRegression.fit_bayes(
    ...     x=[0, 1, 2, 3, 0, 1, 2, 0, 2, 3, 0, 1, 3, 0, 2, 4],
    ...     Z=[0, 0, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1],
    ...     s=["ok", "ok", "worn", "failed", "ok", "worn", "worn", "ok",
    ...        "worn", "failed", "ok", "ok", "worn", "ok", "ok", "worn"],
    ...     i=[1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
    ...     transitions=[("ok", "worn"), ("worn", "failed")],
    ...     model=sp.ExponentialPH,
    ...     priors={"failure_rate": sp.prior.between(0.05, 2),
    ...             "z0": sp.prior.between(-2, 2)})
    >>> lo, hi = model.occupancy_cri(2.0, [1], "worn")
    >>> bool(0 < lo < model.occupancy(2.0, [1], "worn") < hi < 1)
    True
    """

    model_tag = "BayesianPanelMultiStateRegression"

    def _z(self, Z: Any) -> npt.NDArray:
        z: npt.NDArray = self.mle._z(Z)
        return z


def fit(
    cls: Any,
    args: dict,
    *,
    priors: Any = None,
    method: str = "auto",
    points: int | None = None,
) -> Any:
    """The Bayesian fit of a parametric panel multi-state model: ``cls``
    the model's class and ``args`` its ``fit``'s arguments; see
    ``ParametricPanelMultiState.fit_bayes``."""
    from surpyval.utils.no_maximum import quiet_maximum_warnings
    from surpyval.utils.warnings import caller_stacklevel, collecting_warnings

    try:
        with collecting_warnings() as caught:
            with quiet_maximum_warnings(), np.errstate(all="ignore"):
                mle = cls.fit(**args)
    except ValueError as e:
        raise ValueError(
            "fit_bayes starts from the maximum-likelihood fit, which "
            f"refuses these data: {e}"
        ) from None
    # (what the fit says of the maximum, its standard errors and its Wald
    # bounds is not said of a posterior)
    for w in caught:
        if str(w.message).startswith(("Dropped ", "Counting at most")):
            warnings.warn(
                str(w.message), w.category, stacklevel=caller_stacklevel()
            )
    if cls._regression:
        aliased = [
            f"{name} of {pair!r}"
            for pair, m in mle.models.items()
            for name, v in zip(m.covariance_names, np.ravel(m._estimates()))
            if np.isnan(v)
        ]
        if aliased:
            raise ValueError(
                f"The data do not determine {', '.join(aliased)} (the "
                "coefficient of a column that is constant or a combination "
                "of the others). Leave the column out."
            )
    target = PanelTarget(mle)
    return fit_target(
        target,
        panel_priors(priors, target),
        method=method,
        points=points,
        result=(
            BayesianPanelMultiStateRegression
            if cls._regression
            else BayesianPanelMultiState
        ),
    )


__all__ = [
    "BayesianPanelMultiState",
    "BayesianPanelMultiStateRegression",
    "DRAWS",
    "PanelTarget",
    "SEED",
    "fit",
    "panel_priors",
]
