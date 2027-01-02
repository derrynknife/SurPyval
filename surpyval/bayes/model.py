"""``BayesianParametric``: the result of ``fit_bayes``.

It is used like any SurPyval model. Its ``sf``, ``ff``, ``df``, ``hf``,
``Hf``, ``qf``, ``mean`` and ``random`` are those of the **posterior
predictive** distribution: the life of the next unit, with the
uncertainty in the parameters averaged in. Its credible intervals say how
sure we are about the curve itself: ``cri`` (on ``sf``, ``ff``, ``Hf``,
``hf`` or ``df``), ``quantile_cri`` (a B-life), ``mean_cri`` and
``param_cri``.
"""

from __future__ import annotations

import warnings
from copy import copy
from typing import Any

import numpy as np
import numpy.typing as npt
from scipy import integrate, optimize, special, stats

from surpyval.bayes._quantile import log_gap, solve_on_log_time
from surpyval.bayes.likelihood import LogLikelihood, model_parameter_names
from surpyval.bayes.posterior import Posterior
from surpyval.bayes.prior import (
    DistributionPrior,
    Fixed,
    Flat,
    MultivariateNormal,
    NormalOnScale,
    PowerPrior,
    PriorSpec,
    fmt,
    quantity_at,
    shifted,
)
from surpyval.bayes.transforms import Transform
from surpyval.diagnostics.mixin import DiagnoseMixin
from surpyval.serialisation import (
    SerialisableMixin,
    require_model_tag,
    stamp_schema,
)
from surpyval.utils.shapes import keeps_query_shape
from surpyval.utils.surpyval_data import SurpyvalData
from surpyval.utils.validation import (
    check_alpha_ci,
    check_option,
    warn_outside_unit_interval,
)
from surpyval.utils.warnings import caller_stacklevel, ignoring_warnings
from surpyval.utils.ways_out import names_its_missing_bounds

_SIDES = ("two-sided", "lower", "upper")
#: The most times qf's root bracket is widened before it gives up (each
#: step doubles the widening, so 200 reach 2**200 times the posterior's
#: spread of the quantile).
_BRACKET_STEPS = 200
_ON = {
    "sf": "sf",
    "R": "sf",
    "ff": "ff",
    "F": "ff",
    "Hf": "Hf",
    "hf": "hf",
    "df": "df",
}


def _levels(alpha_ci: float, bound: str) -> list[float]:
    check_alpha_ci(alpha_ci)
    if bound == "two-sided":
        return [alpha_ci / 2, 1 - alpha_ci / 2]
    if bound == "lower":
        return [alpha_ci]
    if bound == "upper":
        return [1 - alpha_ci]
    raise ValueError(
        f"bound must be one of {', '.join(_SIDES)}; got {bound!r}."
    )


def _shape_bound(values: npt.NDArray, bound: str) -> npt.NDArray:
    """(m, n_levels) -> (m, 2) two-sided or (m,) one-sided."""
    if bound == "two-sided":
        return values
    return values[..., 0]


def _bound_text(lo: float | None, hi: float | None) -> str:
    """``(0, inf)``: a parameter's open bounds, for a message."""
    return "{}, {}".format(
        "-inf" if lo is None else f"{lo:g}",
        "inf" if hi is None else f"{hi:g}",
    )


@names_its_missing_bounds
class BayesianParametric(DiagnoseMixin, SerialisableMixin):
    """
    A Bayesian fit of a parametric distribution: the posterior of its
    parameters, and the posterior predictive distribution of a new unit's
    life.

    Built by ``Distribution.fit_bayes`` (and ``fit_bayes_from_df``), or
    from another sampler's draws by :meth:`from_draws`.

    Attributes
    ----------
    dist : ParametricFitter
        The distribution.
    params : numpy.ndarray
        The posterior medians of the distribution's parameters (named by
        ``parameter_names``); ``gamma``, ``lfp_p`` and ``f0`` are those of
        the offset, limited-failure proportion and zero inflation.
    posterior : Posterior
        The posterior itself: ``draws``, ``to_dataframe``, ``density``,
        ``marginal``.
    priors : PriorSpec
        The priors as given.
    method : str
        ``"grid"``, ``"conjugate"``, ``"laplace"`` or ``"draws"``.
    log_evidence : float
        The log marginal likelihood (for Bayes factors), where every prior
        is proper; ``nan`` otherwise.
    diagnostics : dict
        How the posterior was computed and how accurately.
    predictive_table : bool
        Whether a posterior of more than 2,000 points reads its predictive
        ``sf``, ``ff``, ``df``, ``hf`` and ``Hf`` from a table built once
        (within 1e-6 of the full sum over the points in ``sf``, ``ff`` and
        ``Hf``, 1e-5 in ``hf`` and ``df``; see "Many points: a table" in
        the Bayesian fitting guide). True by default; False gives the
        full sum everywhere.

    Examples
    --------
    Three of 40 pump seals have failed, and the shape is believed to be
    about 2, between 1.5 and 3:

    >>> import numpy as np
    >>> import surpyval as sp
    >>> x = np.r_[2100, 3400, 4050, np.linspace(1500, 6000, 37)]
    >>> c = np.r_[0, 0, 0, np.ones(37)]
    >>> model = sp.Weibull.fit_bayes(
    ...     x, c, priors={"beta": sp.prior.around(2, between=(1.5, 3))})
    >>> model.method
    'grid'
    >>> bool(model.sf(5000) > 0.5)
    True
    >>> model.param_cri("beta").round(1)
    array([1.4, 3.1])
    """

    model_tag = "BayesianParametric"

    def __init__(
        self,
        dist: Any,
        posterior: Posterior,
        *,
        data: SurpyvalData | None = None,
        priors: PriorSpec | None = None,
        offset: bool = False,
        lfp: bool = False,
        zi: bool = False,
        fixed: dict[str, float] | None = None,
        method: str = "draws",
        log_evidence: float = float("nan"),
        diagnostics: dict | None = None,
        exact: dict | None = None,
    ) -> None:
        self.dist = dist
        self.posterior = posterior
        self.data = data
        self.priors = priors if priors is not None else PriorSpec()
        self.offset, self.lfp, self.zi = bool(offset), bool(lfp), bool(zi)
        self.fixed = dict(fixed or {})
        self.method = method
        self.log_evidence = float(log_evidence)
        self.diagnostics = dict(diagnostics or {})
        self._exact = exact
        self._mle_fit: Any = None
        self._mle_known = False
        self._log_post: Any = None
        self._log_z: float | None = None
        self.unit: str | None = None
        self.predictive_table = True
        self._set_medians()
        self._attach_density()

    # ------------------------------------------------------------------
    # Building
    # ------------------------------------------------------------------
    def _set_medians(self) -> None:
        med = dict(
            zip(self.posterior.parameter_names, self.posterior.median())
        )
        self.params = np.array(
            [med[n] for n in self.dist.parameter_names], dtype=float
        )
        self.gamma = float(med.get("gamma", 0.0))
        self.lfp_p = float(med.get("lfp_p", 1.0))
        self.f0 = float(med.get("f0", 0.0))
        for n in self.dist.parameter_names:
            if n not in ("gamma", "p", "lfp_p", "f0"):
                setattr(self, n, med[n])

    @classmethod
    def _from_grid(
        cls,
        dist: Any,
        data: SurpyvalData | None,
        bound: Any,
        result: Any,
        method: str,
        log_post: Any,
        mle: Any,
    ) -> BayesianParametric:
        theta = bound.full_theta(result.phi)
        free_t = [bound.transforms[i] for i in bound.free_idx]
        post = Posterior(
            bound.names,
            bound.free_names,
            theta,
            np.exp(result.log_w),
            "grid",
            transforms=free_t,
            cell=result.cell,
            shape=result.shape,
        )
        proper = bound.proper and data is not None
        if data is None and bound.proper:
            proper = True
        diag = {
            "method": method,
            "free_parameters": list(bound.free_names),
            "points_per_dim": result.points_per_dim,
            "grid_points": int(len(result.log_w)),
            "refinements": result.refinements,
            "integration_error": result.error,
            "half_width_sd": float(np.max(result.half_widths)),
            "widened": result.checks.get("widened", 0),
            "mode": [float(v) for v in bound.full_theta(result.mode)[0]],
            "ok": True,
            "approximate": False,
        }
        model = cls(
            dist,
            post,
            data=data,
            priors=bound.spec,
            offset=bound.offset,
            lfp=bound.lfp,
            zi=bound.zi,
            fixed=bound.fixed,
            method=method,
            log_evidence=result.log_z if proper else float("nan"),
            diagnostics=diag,
        )
        model._mle_fit = mle
        model._mle_known = data is not None
        model._log_post = log_post
        model._log_z = result.log_z
        model._attach_density()
        return model

    @classmethod
    def _from_laplace(
        cls,
        dist: Any,
        data: SurpyvalData | None,
        bound: Any,
        result: Any,
        log_post: Any,
        mle: Any,
        importance: bool,
    ) -> BayesianParametric:
        """The Laplace engine's result as a model: the normal's draws (with
        their importance weights where reweighted)."""
        theta = bound.full_theta(result.phi)
        free_t = [bound.transforms[i] for i in bound.free_idx]
        normal = {
            "mean": [float(v) for v in result.mode],
            "cov": [[float(v) for v in row] for row in result.cov],
            "reweighted": bool(result.importance),
        }
        post = Posterior(
            bound.names,
            bound.free_names,
            theta,
            np.exp(result.log_w),
            "laplace",
            transforms=free_t,
            normal=normal,
        )
        proper = bound.proper and data is not None
        diag = laplace_diagnostics(result, bound, importance)
        model = cls(
            dist,
            post,
            data=data,
            priors=bound.spec,
            offset=bound.offset,
            lfp=bound.lfp,
            zi=bound.zi,
            fixed=bound.fixed,
            method="laplace",
            log_evidence=result.log_z if proper else float("nan"),
            diagnostics=diag,
        )
        model._mle_fit = mle
        model._mle_known = data is not None
        model._log_post = log_post
        model._log_z = result.log_z
        model._attach_density()
        model._warn_laplace()
        return model

    def _warn_laplace(self) -> None:
        """Warn where the Laplace approximation's checks fail."""
        warn_laplace(self.diagnostics)

    @classmethod
    def _from_conjugate(
        cls, dist: Any, data: SurpyvalData, bound: Any, res: Any
    ) -> BayesianParametric:
        from surpyval.bayes.engines.conjugate import NODES
        from surpyval.bayes.posterior import _CONJUGATE_FAMILIES

        frozen = _CONJUGATE_FAMILIES[res.family](*res.params)
        u = (np.arange(NODES) + 0.5) / NODES
        theta = np.repeat(
            bound.full_theta(np.zeros((1, bound.d)))[:1], NODES, axis=0
        )
        col = bound.names.index(res.name)
        theta[:, col] = frozen.ppf(u)
        exact = {
            "name": res.name,
            "family": res.family,
            "params": list(res.params),
        }
        post = Posterior(
            bound.names,
            bound.free_names,
            theta,
            np.full(NODES, 1.0 / NODES),
            "conjugate",
            transforms=[bound.transforms[i] for i in bound.free_idx],
            exact=exact,
        )
        diag = {
            "method": "conjugate",
            "free_parameters": list(bound.free_names),
            "case": res.label,
            "ok": True,
            "approximate": False,
        }
        return cls(
            dist,
            post,
            data=data,
            priors=bound.spec,
            offset=False,
            fixed=bound.fixed,
            method="conjugate",
            log_evidence=res.log_evidence,
            diagnostics=diag,
            exact=exact,
        )

    @classmethod
    def from_draws(
        cls,
        dist: Any,
        draws: npt.ArrayLike,
        parameter_names: list[str] | None = None,
        data: Any = None,
        priors: Any = None,
        *,
        weights: npt.ArrayLike | None = None,
        diagnostics: dict | None = None,
    ) -> BayesianParametric:
        """
        A Bayesian model from posterior draws made elsewhere (another
        sampler, such as PyMC or Stan).

        Every function, credible interval and plot then works as for a
        fit by ``fit_bayes``; the summaries are computed from the draws.

        Parameters
        ----------
        dist : ParametricFitter
            The distribution the draws are for.
        draws : 2-D array like
            One row per draw, one column per parameter.
        parameter_names : list of str, optional
            The columns' names: the distribution's parameters, and
            ``gamma``, ``lfp_p`` or ``f0`` for an offset, limited-failure
            or zero-inflated model. Defaults to the distribution's
            ``parameter_names``.
        data : SurpyvalData or (x, c, n, t), optional
            The data the draws came from, for ``plot``, ``compare`` and
            ``update``.
        priors : optional
            The priors used, as for ``fit_bayes``, kept for the summary and
            for ``update`` (which then refits with SurPyval's own engine).
        weights : array like, optional
            A weight per draw (importance weights); equal by default.
        diagnostics : dict, optional
            The sampler's diagnostics, kept as given (R-hat, ESS, ...).

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> rng = np.random.default_rng(1)
        >>> draws = np.c_[rng.lognormal(np.log(100), 0.1, 2000),
        ...               rng.lognormal(np.log(2), 0.1, 2000)]
        >>> model = sp.bayes.BayesianParametric.from_draws(
        ...     sp.Weibull, draws, ["alpha", "beta"])
        >>> model.params.round(0)
        array([100.,   2.])
        """
        D = np.atleast_2d(np.asarray(draws, dtype=float))
        names = (
            list(dist.parameter_names)
            if parameter_names is None
            else list(parameter_names)
        )
        if D.shape[1] != len(names):
            raise ValueError(
                f"draws has {D.shape[1]} columns, but {len(names)} names "
                f"were given ({', '.join(names)})."
            )
        missing = [n for n in dist.parameter_names if n not in names]
        if missing:
            raise ValueError(
                f"draws must have a column for every parameter of "
                f"{dist.name}; missing {', '.join(missing)}."
            )
        extra = [
            n
            for n in names
            if n not in dist.parameter_names
            and n not in ("gamma", "lfp_p", "f0")
        ]
        if extra:
            raise ValueError(
                f"Unknown parameter columns {extra}; {dist.name} has "
                f"{', '.join(dist.parameter_names)} (and gamma, lfp_p, f0 "
                "for the offset, limited-failure and zero-inflated forms)."
            )
        if not np.all(np.isfinite(D)):
            raise ValueError("draws must be finite numbers.")
        offset, lfp, zi = (
            ("gamma" in names),
            ("lfp_p" in names),
            ("f0" in names),
        )
        order = model_parameter_names(dist, offset, lfp, zi)
        D = D[:, [names.index(n) for n in order]]
        w = (
            np.full(D.shape[0], 1.0 / D.shape[0])
            if weights is None
            else np.asarray(weights, dtype=float)
        )
        if w.shape != (D.shape[0],) or np.any(w < 0) or not w.sum() > 0:
            raise ValueError(
                "weights must be one non-negative number per draw."
            )
        free = [n for j, n in enumerate(order) if np.ptp(D[:, j]) > 0]
        fixed = {
            n: float(D[0, j]) for j, n in enumerate(order) if n not in free
        }
        bounds_all = list(dist.bounds)
        if offset:
            bounds_all = [(None, None)] + bounds_all
        bounds_all += [(0, 1)] * (int(lfp) + int(zi))
        outside = []
        for j, (n, (lo, hi)) in enumerate(zip(order, bounds_all)):
            below = 0 if lo is None else int(np.sum(D[:, j] <= lo))
            above = 0 if hi is None else int(np.sum(D[:, j] >= hi))
            if below or above:
                outside.append(
                    f"{below + above} of the {D.shape[0]} draws of {n} "
                    f"(bounds {_bound_text(lo, hi)})"
                )
        if outside:
            raise ValueError(
                "Some draws are outside their parameter's bounds, where "
                f"{dist.name} is not defined: {'; '.join(outside)}. Give "
                "the draws on each parameter's own scale (exponentiate a "
                "column sampled on the log scale; take the inverse logit "
                "of one on the logit scale), or drop the draws outside."
            )
        ts = [
            Transform.for_bounds(b)
            for n, b in zip(order, bounds_all)
            if n in free
        ]
        post = Posterior(order, free, D, w, "draws", transforms=ts)
        if data is not None and not isinstance(data, SurpyvalData):
            data = (
                SurpyvalData(*data)
                if isinstance(data, tuple)
                else (SurpyvalData(x=data))
            )
        from surpyval.utils.weights import (
            BAYES_INSTEAD,
            BAYES_WHY,
            refuse_weighted_data,
        )

        refuse_weighted_data(data, "from_draws", BAYES_WHY, BAYES_INSTEAD)
        return cls(
            dist,
            post,
            data=data,
            priors=PriorSpec.parse(priors),
            offset=offset,
            lfp=lfp,
            zi=zi,
            fixed=fixed,
            method="draws",
            diagnostics={
                "method": "draws",
                "ok": True,
                "draws": int(D.shape[0]),
                **(diagnostics or {}),
            },
        )

    # ------------------------------------------------------------------
    # The bound prior and likelihood, rebuilt where needed
    # ------------------------------------------------------------------
    def _bound(self) -> Any:
        from surpyval.bayes.fitting import build_bound

        data = (
            self.data
            if self.data is not None
            else SurpyvalData(x=[1.0], c=[1])
        )
        return build_bound(
            self.dist,
            data,
            self.priors,
            self.offset,
            self.lfp,
            self.zi,
            self.fixed,
        )

    def _attach_density(self) -> None:
        post = self.posterior
        if post.kind == "conjugate":
            fam = post._exact(post.exact["name"]) if post.exact else None
            if fam is not None:
                post.log_density_fn = lambda p, f=fam: f.logpdf(p[:, 0])
            return
        if post.kind == "laplace" and post.normal is not None:
            post.log_density_fn = _normal_density(post)
            return
        if post.kind != "grid":
            return

        model = self

        def log_density(points: npt.NDArray) -> npt.NDArray:
            if model._log_post is None:
                model._rebuild_log_post()
            ts = post.transforms or []
            phi = np.stack(
                [t.to_phi(points[:, j]) for j, t in enumerate(ts)], axis=1
            )
            jac = sum(t.log_jacobian(phi[:, j]) for j, t in enumerate(ts))
            assert model._log_z is not None
            return model._log_post(phi) - model._log_z - jac

        post.log_density_fn = log_density

    def _rebuild_log_post(self) -> None:
        bound = self._bound()
        ll = (
            None
            if self.data is None
            else LogLikelihood(
                self.dist, self.data, self.offset, self.lfp, self.zi
            )
        )

        def log_post(phi: npt.NDArray) -> npt.NDArray:
            phi = np.atleast_2d(phi)
            out = bound.log_prior(phi)
            if ll is not None:
                with np.errstate(all="ignore"):
                    out = out + ll(bound.full_theta(phi))
            return np.where(np.isnan(out), -np.inf, out)

        self._log_post = log_post
        if self._log_z is None:
            self._log_z = float(
                self.diagnostics.get("log_z", self.log_evidence)
            )

    # ------------------------------------------------------------------
    # Names and values
    # ------------------------------------------------------------------
    @property
    def parameter_names(self) -> list[str]:
        """The names of ``params``: the distribution's parameters."""
        return list(self.dist.parameter_names)

    @property
    def extras(self) -> dict[str, float]:
        """The posterior medians of ``gamma``, ``lfp_p`` and ``f0``, where
        the model has them."""
        out = {}
        if self.offset:
            out["gamma"] = self.gamma
        if self.lfp:
            out["lfp_p"] = self.lfp_p
        if self.zi:
            out["f0"] = self.f0
        return out

    @property
    def ok(self) -> bool:
        """Whether the posterior was computed to its stated accuracy."""
        return bool(self.diagnostics.get("ok", True))

    def raise_if_failed(self) -> None:
        """Raise ``ValueError`` where :attr:`ok` is False."""
        if not self.ok:
            raise ValueError(
                f"The Bayesian fit did not pass its checks: {self.diagnostics}"
            )

    def _parameter_bounds(self) -> list[tuple]:
        return list(self.dist.bounds)

    def at_params(self) -> Any:
        """The ordinary (plug-in) model at the posterior medians, for one
        curve instead of the predictive distribution."""
        return self.dist.from_params(list(self.params), **self.extras)

    def draw_models(self, k: int = 100, random_state: Any = None) -> list:
        """
        ``k`` ordinary models, one per posterior draw, for a Monte Carlo
        that needs whole models (a fleet simulation, an RBD).

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> [type(m).__name__ for m in model.draw_models(2, random_state=1)]
        ['Parametric', 'Parametric']
        """
        D = self.posterior.draws(k, random_state)
        names = self.posterior.parameter_names
        out = []
        for row in D:
            v = dict(zip(names, row))
            kw = {}
            if self.offset:
                kw["gamma"] = v["gamma"]
            if self.lfp:
                kw["lfp_p"] = v["lfp_p"]
            if self.zi:
                kw["f0"] = v["f0"]
            out.append(
                self.dist.from_params(
                    [v[n] for n in self.dist.parameter_names], **kw
                )
            )
        return out

    # ------------------------------------------------------------------
    # The functions at every posterior point
    # ------------------------------------------------------------------
    def _theta(self) -> dict[str, npt.NDArray]:
        P = self.posterior.points
        return {
            n: P[:, i] for i, n in enumerate(self.posterior.parameter_names)
        }

    def _components(self, fname: str, x: npt.NDArray) -> npt.NDArray:
        """``fname`` of every posterior point at the 1-D ``x``, shape
        ``(N, len(x))``.

        ``ff`` is each point's own failure function, never ``1 - sf``,
        and ``Hf`` is ``-log1p(-ff)`` where ``ff`` is below one half and
        ``-log(sf)`` above, so each keeps its digits in both tails.
        """
        th = self._theta()
        N = len(self.posterior.weights)
        dp = [th[n][:, None] for n in self.dist.parameter_names]
        gamma = th.get("gamma", np.zeros(N))[:, None]
        p = th.get("lfp_p", np.ones(N))[:, None]
        f0 = th.get("f0", np.zeros(N))[:, None]
        xg = x[None, :] - gamma
        d = self.dist
        plain = not (self.offset or self.lfp or self.zi)
        before = x[None, :] < 0

        def early() -> Any:
            return (p - f0) * shifted(d, "ff", xg, dp)

        def sf() -> Any:
            if plain:
                return d.sf(xg, *dp)
            # (each point's sf is 1 below its own offset)
            s = 1 - p + (p - f0) * shifted(d, "sf", xg, dp)
            if not self.zi:
                return s
            # (before 0 the mass is still ahead: what has failed is the
            # continuous part's, of a point whose offset is below 0)
            return np.where(before, 1 - early(), s)

        def ff() -> Any:
            if plain:
                return d.ff(xg, *dp)
            f = f0 + (p - f0) * shifted(d, "ff", xg, dp)
            return np.where(before, early(), f) if self.zi else f

        def log_sf() -> Any:
            if plain:
                return d.log_sf(xg, *dp)
            ls = np.logaddexp(
                np.log1p(-p), np.log(p - f0) + shifted(d, "log_sf", xg, dp)
            )
            if not self.zi:
                return ls
            return np.where(before, 0.0 + np.log1p(-early()), ls)

        with np.errstate(all="ignore"):
            if fname == "sf":
                return sf()
            if fname == "ff":
                return ff()
            if fname == "log_sf":
                return log_sf()
            if fname == "Hf":
                f = ff()
                return np.where(f < 0.5, -np.log1p(-f), -np.log(sf())) + 0.0
            if fname in ("df", "hf"):
                if plain:
                    dens = d.df(xg, *dp)
                else:
                    dens = (p - f0) * shifted(d, "df", xg, dp)
                if fname == "df":
                    return dens
                return dens / sf()
        raise ValueError(fname)

    def _chunks(self, fname: str, x: npt.NDArray, fn: Any) -> npt.NDArray:
        """``fn(components)`` over ``x`` in chunks, concatenated on the
        last axis."""
        N = max(len(self.posterior.weights), 1)
        step = max(1, 4_000_000 // N)
        parts = [
            fn(self._components(fname, x[i : i + step]))
            for i in range(0, len(x), step)
        ]
        if not parts:
            return fn(self._components(fname, x))
        return np.concatenate(parts, axis=-1)

    def _closed_predictive(self) -> Any:
        """The predictive distribution as an ordinary model where it is
        one exactly (Normal with sigma known; Bernoulli)."""
        ex = self._exact
        if ex is None:
            return None
        if ex["family"] == "normal":
            m, s = ex["params"]
            sigma = self.fixed["sigma"]
            return self.dist.from_params([m, float(np.hypot(sigma, s))])
        if ex["family"] == "beta":
            a, b = ex["params"]
            return self.dist.from_params([a / (a + b)])
        return None

    def _lomax(self) -> tuple[float, float] | None:
        ex = self._exact
        if ex is not None and ex["family"] == "gamma":
            a, b = ex["params"]
            return float(a), float(b)
        return None

    @staticmethod
    def _lomax_predict(
        fname: str, xs: npt.NDArray, a: float, b: float
    ) -> npt.NDArray:
        """The Exponential-Gamma predictive (a Lomax of shape ``a`` and
        scale ``b``) on the log scale: ``H(x) = a log(1 + x / b)``. The
        plain form, ``a b^a / (b + x)^(a + 1)``, overflows once ``b^a``
        passes 1e308, which a prior on a rate per hour (``b`` near 1e9
        hours) does at ``a`` of about 34."""
        xp = np.maximum(xs, 0.0)
        with np.errstate(all="ignore"):
            H = a * np.log1p(xp / b)
            h = np.where(xs >= 0, a / (b + xp), 0.0)
            out = {
                "sf": lambda: np.exp(-H),
                "ff": lambda: -np.expm1(-H),
                "Hf": lambda: H,
                "df": lambda: h * np.exp(-H),
                "hf": lambda: h,
            }[fname]()
        return np.asarray(out, dtype=float)

    def _expect(self, fname: str, x: npt.NDArray) -> npt.NDArray:
        # (not ``weights @ v``: a matrix product's summation order depends
        # on a query point's place in x, Posterior.expectation's does not)
        post = self.posterior
        return self._chunks(
            fname, x, lambda v: post.expectation(np.nan_to_num(v, nan=0))
        )

    def _probabilities(
        self, x: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The predictive ``(ff, sf)``: the posterior averages of the
        points' own ``ff`` and ``sf``, each a sum of positive terms and so
        accurate to a rounding however small it is. The smaller of the
        two is kept and the other is one minus it (a double next to 1
        loses nothing that way), so the pair sums to 1 and is exactly
        ``(0, 1)`` below the support: the weights sum to 1 only to a
        rounding, which would otherwise be what ``sf`` reads there.

        ``sf`` is not worked out where ``ff`` is well below one half, and so
        the smaller: it would not be read."""
        F = np.clip(self._expect("ff", x), 0.0, 1.0)
        S = np.ones(F.shape)
        late = ~(F < 0.49)
        if np.any(late):
            S[late] = np.clip(self._expect("sf", x[late]), 0.0, 1.0)
        small = F <= S
        return np.where(small, F, 1.0 - S), np.where(small, 1.0 - F, S)

    def _probability(self, fname: str, x: npt.NDArray) -> npt.NDArray:
        """The predictive ``ff`` or ``sf`` (see ``_probabilities``)."""
        F, S = self._probabilities(x)
        return F if fname == "ff" else S

    def _log_sf(self, x: npt.NDArray) -> npt.NDArray:
        """``log sf`` of the predictive distribution from the points'
        ``log_sf``, for times so late that ``sf`` itself underflows."""
        with np.errstate(all="ignore"):
            log_w = np.log(self.posterior.weights)[:, None]

            def fold(v: npt.NDArray) -> npt.NDArray:
                v = np.where(np.isnan(v), -np.inf, v)
                return np.asarray(special.logsumexp(v + log_w, axis=0))

            return self._chunks("log_sf", x, fold)

    def _cumulative_hazard(self, x: npt.NDArray) -> npt.NDArray:
        """``-log sf`` with its digits in both tails: ``-log1p(-ff)``
        where ``ff`` is below one half (``sf`` is then a rounding from 1,
        and its log has no digits), ``-log(sf)`` above, and the points'
        ``log_sf`` where ``sf`` underflows."""
        f, s = self._probabilities(x)
        with np.errstate(divide="ignore"):
            out = np.where(f < 0.5, -np.log1p(-f), -np.log(s))
        gone = ~(f < 0.5) & (s < 1e-290)
        if np.any(gone):
            out[gone] = -self._log_sf(x[gone])
        return out + 0.0

    def _summed(self, fname: str, flat: npt.NDArray) -> npt.NDArray:
        """The predictive ``fname`` at the 1-D ``flat`` by the full sum
        over the posterior's points."""
        with np.errstate(all="ignore"):
            if fname in ("sf", "ff"):
                out = self._probability(fname, flat)
            elif fname == "Hf":
                out = self._cumulative_hazard(flat)
            elif fname == "df":
                out = self._expect("df", flat)
            else:
                out = self._expect("df", flat) / self._probability("sf", flat)
        return np.asarray(out, dtype=float)

    def _exact_at(
        self, t: npt.NDArray
    ) -> tuple[npt.NDArray, npt.NDArray, npt.NDArray, npt.NDArray]:
        """The predictive ``(ff, sf, df, Hf)`` at the 1-D ``t`` by the full
        sum (the nodes of the predictive table)."""
        # (a matrix product: the nodes' values need not be reproducible to
        # the last bit whatever their place, as the predictive's own are)
        w = self.posterior.weights

        def mean(fname: str) -> npt.NDArray:
            return self._chunks(fname, t, lambda v: w @ np.nan_to_num(v))

        F = np.clip(mean("ff"), 0.0, 1.0)
        S = np.clip(mean("sf"), 0.0, 1.0)
        small = F <= S
        F, S = np.where(small, F, 1.0 - S), np.where(small, 1.0 - F, S)
        f = mean("df")
        with np.errstate(divide="ignore"):
            H = np.where(F < 0.5, -np.log1p(-F), -np.log(S))
        gone = ~(F < 0.5) & (S < 1e-290)
        if np.any(gone):
            H[gone] = -self._log_sf(t[gone])
        return F, S, f, H + 0.0

    def _table(self) -> Any:
        """The predictive tabulated to ``RTOL`` (built once, on first use)
        where the posterior has more than ``TABULATE_ABOVE`` points and
        ``predictive_table`` is on; else None (the full sum is used)."""
        from surpyval.bayes import _predictive_table as pt

        if not getattr(self, "predictive_table", True):
            return None
        if self.dist.discrete or len(self.posterior.weights) <= (
            pt.TABULATE_ABOVE
        ):
            return None
        if self._closed_predictive() is not None or self._lomax() is not None:
            return None
        held = self.__dict__.get("_ptable")
        # (keyed to the posterior: a copy given other points rebuilds it)
        if held is None or held[0] is not self.posterior:
            with np.errstate(all="ignore"):
                table = pt.PredictiveTable(self, self._exact_at)
            held = (self.posterior, table)
            self.__dict__["_ptable"] = held
        return held[1] if held[1].ok else None

    def _predict(self, fname: str, x: Any) -> npt.NDArray:
        x = np.asarray(x, dtype=float)
        closed = self._closed_predictive()
        if closed is not None:
            return np.asarray(getattr(closed, fname)(x), dtype=float)
        nan = np.isnan(x)
        xs = np.where(nan, 0.0, x)
        lomax = self._lomax()
        if lomax is not None:
            out = self._lomax_predict(fname, xs, *lomax)
            return np.where(nan, np.nan, out)
        flat = xs.ravel()
        table = self._table()
        if table is None:
            out = self._summed(fname, flat)
        else:
            out = np.empty(flat.shape)
            where, H, h = table.read(flat)
            known = where > 0
            with np.errstate(all="ignore"):
                F = -np.expm1(-H)
                S = np.exp(-H)
                # (paired as the full sum's are: the smaller kept, the
                # larger one minus it)
                small = F <= S
                F, S = np.where(small, F, 1.0 - S), np.where(small, 1.0 - F, S)
                vals = {
                    "sf": S,
                    "ff": F,
                    "Hf": H,
                    "hf": h,
                    "df": h * S,
                }[fname]
            out[known] = vals[known]
            if not np.all(known):
                out[~known] = self._summed(fname, flat[~known])
        out = np.asarray(out, dtype=float).reshape(xs.shape)
        return np.where(nan, np.nan, out)

    # ------------------------------------------------------------------
    # The predictive distribution
    # ------------------------------------------------------------------
    @keeps_query_shape
    def sf(self, x: npt.ArrayLike) -> npt.NDArray:
        """
        The survival function of a new unit: the posterior mean of the
        survival function, :math:`S(x) = E[S(x \\mid \\theta)]`.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> float(model.sf(100).round(4))
        0.6806
        """
        return self._predict("sf", x)

    @keeps_query_shape
    def ff(self, x: npt.ArrayLike) -> npt.NDArray:
        """The failure function of a new unit: the posterior mean of the
        failure function, :math:`F(x) = E[F(x \\mid \\theta)]`. It is
        computed as that, not as ``1 - sf``, so a failure probability of
        1e-12 has as many correct digits as one of 0.5.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> float(model.ff(100).round(4))
        0.3194
        """
        return self._predict("ff", x)

    @keeps_query_shape
    def df(self, x: npt.ArrayLike) -> npt.NDArray:
        """The density of a new unit's life, the posterior mean of the
        density.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> float(model.df(100).round(6))
        0.002521
        """
        return self._predict("df", x)

    @keeps_query_shape
    def hf(self, x: npt.ArrayLike) -> npt.NDArray:
        """The hazard of a new unit, ``df / sf`` of the predictive
        distribution.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> float(model.hf(100).round(6))
        0.003704
        """
        return self._predict("hf", x)

    @keeps_query_shape
    def Hf(self, x: npt.ArrayLike) -> npt.NDArray:
        """The cumulative hazard of a new unit, ``-log sf``, computed as
        ``-log1p(-ff)`` where ``ff`` is below one half, so it keeps its
        digits where nearly nothing has failed as well as where nearly
        everything has.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> float(model.Hf(100).round(4))
        0.3848
        """
        return self._predict("Hf", x)

    @keeps_query_shape
    def qf(self, p: npt.ArrayLike) -> npt.NDArray:
        """
        The quantile function of a new unit's life: the time by which a
        fraction ``p`` of new units will have failed, all things
        considered. (This is not the posterior median of the B-life,
        which :meth:`quantile_cri` gives with its interval.)

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> float(model.qf(0.5).round(1))
        185.8

        It is found on the log of ``ff`` for ``p`` up to one half and on
        the log of ``sf`` above, so it inverts both tails
        (``p = 1e-12`` and ``p = 1 - 1e-12`` alike). A limited failure
        population's quantile is ``inf`` for ``p`` above the proportion
        that ever fails.
        """
        u = np.asarray(p, dtype=float)
        closed = self._closed_predictive()
        if closed is not None:
            return np.asarray(closed.qf(u), dtype=float)
        outside = warn_outside_unit_interval(u)
        out = np.full(u.shape, np.nan)
        lomax = self._lomax()
        for i, ui in enumerate(u):
            if outside[i] or np.isnan(ui):
                continue
            if lomax is not None:
                a, b = lomax
                with np.errstate(divide="ignore"):
                    out[i] = b * np.expm1(-np.log1p(-ui) / a)
                continue
            out[i] = self._qf_one(float(ui))
        return out

    def _qf_one(self, u: float) -> float:
        # Only a limited failure population's ff stops short of 1
        top = 1.0
        if self.lfp:
            held = self.__dict__.get("_ff_top")
            if held is None or held[0] is not self.posterior:
                v = float(self._predict("ff", np.array([np.inf]))[0])
                held = (self.posterior, v)
                self.__dict__["_ff_top"] = held
            top = held[1]
        if u >= top - 1e-15 and top < 1:
            return float("inf")
        lo_edge = float(self.dist.support[0])
        if u >= 1:
            return float(self.dist.support[1])
        th = self._theta()
        # Below the predictive support's lower edge nothing has failed:
        # the edge is the smallest of the points' support edges plus their
        # offsets, or 0 for the zero-inflation mass. qf(0) is that edge
        # (not the posterior median offset, which is above qf of small p).
        edge = lo_edge
        if self.offset:
            edge = lo_edge + float(np.min(th["gamma"]))
        if self.zi:
            edge = min(edge, 0.0)
        if u == 0:
            return edge
        with np.errstate(all="ignore"):
            comp = np.asarray(
                quantity_at(self.dist, ("q", u), th), dtype=float
            )
        comp = comp[np.isfinite(comp)]
        if comp.size == 0:
            return float("nan")
        a, b = float(comp.min()), float(comp.max())
        # (sought on a scale where the function has digits, log_gap)
        f = log_gap(lambda name, t: self._predict(name, np.array([t]))[0], u)

        # (the bracket stops at the predictive support's lower edge)
        a = max(a, edge)
        # (a time typical of the points' own quantiles: the tolerance
        # below is in its units, so it does not depend on the time unit)
        scale = float(np.median(np.abs(comp)))
        if self.zi and edge < 0:
            a, b, edge = self._beside_the_mass(u, a, b, edge, scale)
            if a == b:
                return a
        span = max(b - a, abs(b), 1e-12)
        fa = f(a)
        for _ in range(_BRACKET_STEPS):
            if not fa > 0 or a <= edge:
                break
            a = max(a - span, edge)
            span *= 2
            fa = f(a)
        if np.isnan(fa):
            return self._qf_failed(u, "nan")
        if fa > 0 and a > edge or not np.isfinite(a):
            return self._qf_failed(u, "below")
        if fa > 0:
            # the predictive failure function is above u from its lower
            # edge on (the zero-inflation mass at 0): the quantile is there
            return a
        span = max(b - a, abs(b), 1e-12)
        fb = f(b)
        for _ in range(_BRACKET_STEPS):
            if not fb < 0:
                break
            b += span
            span *= 2
            fb = f(b)
        if np.isnan(fb):
            return self._qf_failed(u, "nan")
        if fb < 0 or not np.isfinite(b):
            return self._qf_failed(u, "above")
        if a == b or fa == 0:
            return a
        if fb == 0:
            return b
        if a >= 0:
            return solve_on_log_time(f, a, b, fb)
        return float(
            optimize.brentq(
                f,
                a,
                b,
                xtol=max(1e-15 * scale, 5e-324),
                rtol=1e-14,
                maxiter=1000,
            )
        )

    def _beside_the_mass(
        self, u: float, a: float, b: float, edge: float, scale: float
    ) -> tuple[float, float, float]:
        """The bracket ``(a, b)`` and lower ``edge`` of the predictive
        quantile at ``u`` where some fail before 0 (a negative offset): the
        mass at 0 is a step past them, and the quantile is 0 across it
        (``a == b == 0``), or wholly on one side."""
        before = float(np.nextafter(0.0, -1.0))
        step = self._predict("ff", np.array([before, 0.0]))
        if step[0] <= u <= step[1]:
            return 0.0, 0.0, edge
        if u < step[0]:
            a = max(min(a, before - max(scale, 1e-12)), edge)
            return a, before, edge
        return max(a, 0.0), max(b, scale, 1e-12), 0.0

    def _qf_failed(self, u: float, why: str) -> float:
        """NaN, with a warning that says why, where the predictive quantile
        could not be bracketed."""
        reason = {
            "below": "the predictive failure function did not fall below "
            "it on the way down to the support's lower edge",
            "above": "the predictive failure function did not reach it",
            "nan": "the predictive failure function is undefined (NaN) "
            "near it",
        }[why]
        warnings.warn(
            f"qf({u:g}) is NaN: {reason}. Check the fit (summary(), "
            "diagnostics) or quote the posterior B-life from "
            "quantile_cri.",
            stacklevel=caller_stacklevel(),
        )
        return float("nan")

    def cs(self, x: npt.ArrayLike, given: npt.ArrayLike) -> npt.NDArray:
        """The chance a new unit that has survived to ``given`` survives a
        further ``x``: ``sf(x + given) / sf(given)``.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> float(model.cs(100, 100).round(4))
        0.6996
        """
        x = np.asarray(x, dtype=float)
        g = np.asarray(given, dtype=float)
        with np.errstate(all="ignore"):
            return self.sf(x + g) / self.sf(g)

    def random(self, size: Any, random_state: Any = None) -> npt.NDArray:
        """
        Draws of a new unit's life from the predictive distribution.

        Each life takes one uniform number. Where the predictive
        distribution has a closed form (a conjugate fit) the life is its
        quantile at that number. Otherwise the number first picks a
        posterior point, by where it falls among the points' cumulative
        weights, and its place within that point's share, rescaled to
        (0, 1), is the probability at which that point's own quantile is
        the life. The draws therefore follow exactly the distribution
        ``sf``, ``ff`` and ``qf`` describe.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> model.random(3, random_state=1).shape
        (3,)
        """
        from surpyval.univariate.parametric.parametric import draw_state

        rng = draw_state(random_state)
        if rng is None:
            # numpy's global stream, so np.random.seed reproduces it
            rng = np.random.mtrand._rand
        shape = (size,) if np.isscalar(size) else tuple(size)
        total = int(np.prod(shape))
        u = rng.uniform(size=total)
        closed = self._closed_predictive()
        lomax = self._lomax()
        if closed is not None:
            x = self.dist.qf(u, *closed.params)
            return np.asarray(x, dtype=float).reshape(shape)
        if lomax is not None:
            a, b = lomax
            x = b * np.expm1(-np.log1p(-u) / a)
            return np.asarray(x, dtype=float).reshape(shape)
        post = self.posterior
        N = len(post.weights)
        edges = np.concatenate([[0.0], np.cumsum(post.weights)])
        edges /= edges[-1]
        # (a point of no weight has an empty share, and is never picked)
        idx = np.clip(np.searchsorted(edges, u, side="right") - 1, 0, N - 1)
        with np.errstate(all="ignore"):
            v = (u - edges[idx]) / (edges[idx + 1] - edges[idx])
        # Held inside (0, 1): the uniform number can fall on the edge of a
        # share, and a quantile at 0 is the support's lower edge (minus
        # infinity for a Normal)
        v = np.clip(v, 2.0**-54, 1 - 2.0**-53)
        P = post.points[idx]
        th = {n: P[:, i] for i, n in enumerate(post.parameter_names)}
        if self.dist.discrete:
            return self.dist.qf(v, th["p"]).reshape(shape)
        gamma = th.get("gamma", 0.0)
        p = th.get("lfp_p", 1.0)
        f0 = th.get("f0", 0.0)
        with np.errstate(all="ignore"):
            dp = [th[n] for n in self.dist.parameter_names]
            # (the share that fails before 0, of a negative offset)
            early = np.where(
                (np.asarray(f0) > 0) & (np.asarray(gamma) < 0),
                (p - f0) * shifted(self.dist, "ff", 0.0 - gamma, dp),
                0.0,
            )
            behind = np.where(v < early, 0.0, f0)
            base = np.clip((v - behind) / (p - f0), 0, 1)
            x = gamma + self.dist.qf(base, *dp)
            x = np.where((v >= early) & (v < early + f0), 0.0, x)
            x = np.where(v > p, np.inf, x)
        return np.asarray(x, dtype=float).reshape(shape)

    def _component_means(self) -> npt.NDArray:
        th = self._theta()
        with np.errstate(all="ignore"):
            m = np.asarray(quantity_at(self.dist, ("mean",), th), dtype=float)
        if self.zi:
            m = (1 - th["f0"]) * m
        if self.lfp:
            m = np.where(th["lfp_p"] < 1, np.inf, m)
        return m

    def mean(self) -> float:
        """
        The mean life of a new unit: the posterior mean of the mean.
        Infinite where any posterior point's mean is (a limited failure
        population, a LogLogistic's beta at or below 1), with a warning
        that says how probable that is; and for an Exponential whose
        rate has a Gamma posterior of shape 1 or less, with a warning too.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> round(model.mean(), 1)
        312.5
        """
        lomax = self._lomax()
        if lomax is not None:
            a, b = lomax
            if a > 1:
                return float(b / (a - 1))
            warnings.warn(
                f"The mean life of a new unit is infinite: "
                f"{self._rate_too_loose(a)}. Quote a B-life (qf, "
                f"quantile_cri) instead.",
                stacklevel=caller_stacklevel(),
            )
            return float("inf")
        closed = self._closed_predictive()
        if closed is not None:
            return float(closed.mean())
        m = self._component_means()
        w = self.posterior.weights
        bad = ~np.isfinite(m)
        # (parameter values with less than 1e-12 of the posterior between
        # them are below what the grid resolves)
        if float(w[bad].sum()) > 1e-12:
            mass = float(w[bad].sum())
            warnings.warn(
                f"The mean life of a new unit is infinite: the posterior "
                f"gives probability {mass:.3g} to parameters whose mean is "
                f"infinite. Quote a B-life (qf, quantile_cri) instead.",
                stacklevel=caller_stacklevel(),
            )
            return float("inf")
        return float(w[~bad] @ m[~bad] / w[~bad].sum())

    def _rate_too_loose(self, a: float) -> str:
        """Why a failure rate whose posterior is a Gamma of shape ``a``,
        at or below 1, gives an infinite mean life."""
        return (
            f"the posterior of {self.dist.parameter_names[0]} is a Gamma of "
            f"shape {a:.3g} (the prior's plus the failures), and the mean "
            "of 1 / rate is finite only for a shape above 1"
        )

    def _component_moment(self, k: int) -> npt.NDArray:
        th = self._theta()
        dp = [th[n] for n in self.dist.parameter_names]
        try:
            with np.errstate(all="ignore"):
                m = np.asarray(self.dist.moment(k, *dp), dtype=float)
            if m.shape != dp[0].shape:
                raise ValueError
        except (ValueError, TypeError):
            m = np.array(
                [
                    float(self.dist.moment(k, *[a[i] for a in dp]))
                    for i in range(len(dp[0]))
                ]
            )
        return m

    def _component_var(self) -> npt.NDArray:
        """The variance of the base distribution at each point, by its own
        formula (not from the moments, whose difference loses the digits of
        a small spread beside a large mean)."""
        th = self._theta()
        dp = [
            np.asarray(th[n], dtype=float) for n in self.dist.parameter_names
        ]
        try:
            with np.errstate(all="ignore"):
                v = np.asarray(self.dist._var(*dp), dtype=float)
            if v.shape != dp[0].shape:
                raise ValueError
        except (ValueError, TypeError):
            v = np.array(
                [
                    float(self.dist._var(*[a[i] for a in dp]))
                    for i in range(len(dp[0]))
                ]
            )
        return v

    def moment(self, n: int) -> float:
        """The ``n``-th raw moment of a new unit's life (no offset,
        limited-failure or zero-inflated form)."""
        if self.offset or self.lfp or self.zi:
            raise ValueError(
                "moment() takes the plain distribution; this model has an "
                "offset, limited failure population or zero inflation. Use "
                "mean() and var(), which take those forms."
            )
        return float(self.posterior.weights @ self._component_moment(n))

    def var(self) -> float:
        """The variance of a new unit's life (the predictive variance:
        the posterior mean of each variance plus the variance of the
        means), with the offset and the zero-inflation mass at 0 counted;
        infinite where the mean is (a limited failure population), and
        with a warning where the mean is finite and it is not."""
        lomax = self._lomax()
        if lomax is not None:
            # The Exponential-Gamma predictive is a Lomax of shape a and
            # scale b: its variance is b^2 a / ((a - 1)^2 (a - 2)), infinite
            # for a <= 2 (and its mean for a <= 1)
            a, b = lomax
            if a <= 1:
                return self.mean()  # infinite, and says why
            if a <= 2:
                return self._infinite_variance(
                    f"the posterior of {self.dist.parameter_names[0]} is a "
                    f"Gamma of shape {a:.3g} (the prior's plus the failures)"
                    ", and the variance of 1 / rate is finite only for a "
                    "shape above 2"
                )
            return float(b**2 * a / ((a - 1) ** 2 * (a - 2)))
        closed = self._closed_predictive()
        if closed is not None:
            # Exact, as mean() is: Normal(m, sqrt(sigma^2 + s^2)), or the
            # Bernoulli at the posterior mean of p
            return float(closed.var())
        m1 = self.mean()
        if not np.isfinite(m1):
            return float("inf")
        if not (self.offset or self.lfp or self.zi):
            w = self.posterior.weights
            each, means = self._component_var(), self._component_moment(1)
            ok = np.isfinite(each) & np.isfinite(means)
            lost = float(w[~ok].sum())
            if lost > 1e-12:
                return self._infinite_variance(
                    f"the posterior gives probability {lost:.3g} to "
                    "parameters whose variance is infinite"
                )
            # The mean of the variances and the variance of the means
            return float(w[ok] @ (each[ok] + (means[ok] - m1) ** 2))
        # Each point's life is B (gamma + Y): B is 1 but for the mass f0
        # at 0, Y the base distribution. Its variance is
        # (1 - f0) var(Y) + f0 (1 - f0) (gamma + E[Y])^2 and its mean
        # (1 - f0) (gamma + E[Y]) (lfp_p is 1 at every point here, or the
        # mean above was infinite).
        th = self._theta()
        N = len(self.posterior.weights)
        gamma = th.get("gamma", np.zeros(N))
        f0 = th.get("f0", np.zeros(N))
        ey = self._component_moment(1)
        with np.errstate(all="ignore"):
            vy = self._component_var()
            means = (1 - f0) * (gamma + ey)
            v = (1 - f0) * vy + f0 * (1 - f0) * (gamma + ey) ** 2
        w = self.posterior.weights
        ok = np.isfinite(v) & np.isfinite(means)
        lost = float(w[~ok].sum())
        if lost > 1e-12:
            return self._infinite_variance(
                f"the posterior gives probability {lost:.3g} to parameters "
                "whose variance is infinite"
            )
        w = w[ok] / w[ok].sum()
        return float(w @ v[ok] + w @ (means[ok] - m1) ** 2)

    def _infinite_variance(self, why: str) -> float:
        """Infinity, with a warning that says ``why`` the variance of a
        new unit's life is, though its mean is finite (#2043)."""
        warnings.warn(
            f"The variance of a new unit's life is infinite: {why}. Its "
            "mean is finite. Quote quantiles for the spread (qf) instead.",
            stacklevel=caller_stacklevel(),
        )
        return float("inf")

    def mrl(self, x: npt.ArrayLike) -> npt.NDArray:
        """The mean residual life of a new unit at ``x``: the expected
        further life of one that has survived to ``x``, from the
        predictive survival function. Infinite where :meth:`mean` is (the
        predictive survival then falls no faster than ``1 / t``, or levels
        off): where the posterior gives more than 1e-12 to parameters
        whose mean is infinite, a LogLogistic's beta at or below 1 or a
        limited failure population. A warning then says how probable that
        is, as :meth:`mean`'s does. An Exponential's is infinite, with a
        warning, where its rate has a Gamma posterior of shape 1 or
        less."""
        xs = np.asarray(x, dtype=float).reshape(-1)
        out = np.empty(xs.shape)
        lomax = self._lomax()
        endless: float | None = None
        for i, xi in enumerate(xs):
            s = float(self.sf(xi))
            if lomax is not None and s > 0:
                # The Lomax's is linear in x, (b + x) / (a - 1) (infinite
                # with its mean, for a <= 1); before 0 the unit has all
                # of its life to come, and the wait to 0
                a, b = lomax
                rest = (b + max(xi, 0.0)) / (a - 1) if a > 1 else np.inf
                out[i] = rest + max(-xi, 0.0)
                continue
            if s <= 0 or np.isnan(s):
                out[i] = np.nan
                continue
            # The nodes of a rule over the half-line are at most a few
            # hundred from its start, so it is taken in the unit's own
            # time: how long half of the survivors last from xi, to
            # within a factor of 6 (lives in the millions gave -1). The
            # far tail has a rule of its own, or a heavy one is missed.
            steps = 2.0 ** np.arange(-100.0, 101.0, 5.0)
            half = np.asarray(self.sf(xi + steps)) < 0.5 * s
            scale = float(steps[np.argmax(half)]) / 6 if half.any() else 1.0
            # Infinite by the rule of mean(), whatever x is. The points'
            # means (slow for a few distributions) are asked for only
            # where the survival far out leaves room for one: 1e-12 of the
            # posterior at a mean that is infinite keeps t S(t) above
            # about 1e-12, where any lighter tail has let it fall.
            if endless is None:
                far_out = 2.0**200
                left = float(self.sf(xi + scale * far_out)) * far_out
                endless = 0.0
                if left > 1e-14 * s:
                    endless = self._infinite_mean_mass()
            if endless > 1e-12:
                out[i] = np.inf
                continue

            def alive(u: float, xi: float = xi, scale: float = scale) -> float:
                return float(self.sf(xi + scale * u))

            # (full_output: quad then returns its complaint, as a fourth
            # value, rather than warning of it)
            near = integrate.quad(alive, 0, 30, limit=200, full_output=1)
            far = integrate.quad(
                alive,
                30,
                np.inf,
                limit=200,
                epsabs=1e-9 * near[0],
                full_output=1,
            )
            if len(near) > 3 or len(far) > 3:
                # A tail too heavy for quad to sum (a LogLogistic's with
                # beta a little above 1), of a mean that is finite: the
                # mean, which has a closed form, and the integral below x
                # give it, E[(T - x)+] = E[T] - x + E[(x - T)+]
                out[i] = (self.mean() - xi + self._below(xi, scale)) / s
                continue
            out[i] = scale * (near[0] + far[0]) / s
        why = None
        if endless is not None and endless > 1e-12:
            why = (
                f"the posterior gives probability {endless:.3g} to "
                "parameters whose mean is infinite"
            )
        elif lomax is not None and np.isposinf(out).any():
            why = self._rate_too_loose(lomax[0])
        if why is not None:
            warnings.warn(
                f"The mean residual life of a new unit is infinite: {why}. "
                f"Quote a quantile of the further life instead: the median "
                f"is qf(1 - 0.5 * sf(x)) - x.",
                stacklevel=caller_stacklevel(),
            )
        return out[0] if np.ndim(x) == 0 else out.reshape(np.shape(x))

    def _infinite_mean_mass(self) -> float:
        """The posterior probability of the parameters whose mean is
        infinite; more than 1e-12 makes a new unit's infinite, the rule
        of :meth:`mean`."""
        endless = np.isposinf(self._component_means())
        return float(self.posterior.weights[endless].sum())

    def _below(self, x: float, scale: float) -> float:
        """The integral of the predictive ``ff`` up to ``x``,
        ``E[(x - T)+]``, taken in units of ``scale``."""
        start = float(self.dist.support[0])
        if np.isfinite(start):
            gamma = self._theta().get("gamma", np.zeros(1))
            start += min(0.0, float(np.min(gamma)))
        if x <= start:
            return 0.0
        value = integrate.quad(
            lambda u: float(self.ff(x - scale * u)),
            0,
            (x - start) / scale,
            limit=200,
            epsrel=1e-11,
            full_output=1,
        )[0]
        return scale * float(value)

    # ------------------------------------------------------------------
    # Credible intervals
    # ------------------------------------------------------------------
    def _monotone(self, g: Any, levels: list[float]) -> npt.NDArray | None:
        """For a conjugate (one-parameter) posterior and ``g`` monotone in
        that parameter: the exact quantiles of ``g``, ``(m, levels)``."""
        ex = self._exact
        if ex is None:
            return None
        post = self.posterior
        col = post.parameter_names.index(ex["name"])
        rows = []
        for q in levels:
            pts = post.points[:2].copy()
            pts[0, col] = post.quantile(ex["name"], q)
            pts[1, col] = post.quantile(ex["name"], 1 - q)
            rows.append(g(pts))
        vals = np.stack(rows, axis=-1)  # (2, m, levels)
        lo_hi = np.where(
            np.asarray(levels) < 0.5,
            np.minimum(vals[0], vals[1]),
            np.maximum(vals[0], vals[1]),
        )
        at_half = np.isclose(levels, 0.5)
        if np.any(at_half):
            lo_hi[..., at_half] = vals[0][..., at_half]
        return lo_hi

    def _sub(self, pts: npt.NDArray) -> BayesianParametric:
        m = copy(self)
        m.posterior = Posterior(
            self.posterior.parameter_names,
            self.posterior.free_names,
            pts,
            np.full(len(pts), 1.0 / len(pts)),
            "draws",
        )
        return m

    @keeps_query_shape
    def cri(
        self,
        x: npt.ArrayLike,
        on: str = "sf",
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        point: bool = False,
    ) -> npt.NDArray:
        """
        The credible interval on a function of time: the range in which
        the curve lies with posterior probability ``1 - alpha_ci``, given
        the prior and the data (equal-tailed).

        Parameters
        ----------
        x : array like
            The times.
        on : {'sf', 'ff', 'Hf', 'hf', 'df'}, optional
            The function (``'R'`` and ``'F'`` are ``'sf'`` and ``'ff'``).
            Defaults to ``'sf'``.
        alpha_ci : float, optional
            The total tail probability: 0.05 gives a 95% credible
            interval. Defaults to 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            A two-sided interval (``[lower, upper]`` on a last axis) or one
            end of it at level ``alpha_ci``.
        point : bool, optional
            Return the posterior median of the function instead.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> model.cri(100).round(3)
        array([0.441, 0.878])
        """
        check_alpha_ci(alpha_ci)
        if on not in _ON:
            raise ValueError(
                f"on must be one of {', '.join(_ON)}; got {on!r}."
            )
        fname = _ON[on]
        levels = [0.5] if point else _levels(alpha_ci, bound)
        x = np.asarray(x, dtype=float)
        if fname in ("ff", "Hf"):
            # From the bounds on sf, so the three always agree; the bound
            # on ff comes with it from the points' own ff (a bound on sf
            # within a rounding of 1 has no digits of ff or Hf left).
            s, f = self._probability_quantiles(x, levels)
            if fname == "ff":
                out = f + 0.0
            else:
                with np.errstate(all="ignore"):
                    out = np.where(f < 0.5, -np.log1p(-f), -np.log(s)) + 0.0
        else:
            out = self._function_quantiles(fname, x, levels)
        if point:
            return out[..., 0]
        return _shape_bound(out, bound)

    def _probability_quantiles(
        self, x: npt.NDArray, levels: list[float]
    ) -> tuple[npt.NDArray, npt.NDArray]:
        """The posterior quantiles of ``ff`` at ``levels`` and, with
        them, of ``sf`` at ``1 - levels``: ``(sf, ff)``, each
        ``(len(x), len(levels))``, the two summing to 1 and each with
        its digits where it is small."""
        flipped = [1 - q for q in levels]
        if self._exact is not None:
            return (
                self._function_quantiles("sf", x, flipped),
                self._function_quantiles("ff", x, levels),
            )
        nan = np.isnan(x)
        xs = np.where(nan, 0.0, x)
        post = self.posterior
        N = max(len(post.weights), 1)
        step = max(1, 2_000_000 // N)
        parts_s, parts_f = [], []
        with np.errstate(all="ignore"):
            for i in range(0, max(len(xs), 1), step):
                chunk = xs[i : i + step]
                s, f = post.wquantile(
                    self._components("sf", chunk),
                    flipped,
                    complement=self._components("ff", chunk),
                )
                parts_s.append(np.asarray(s, dtype=float))
                parts_f.append(np.asarray(f, dtype=float))
        shape = (len(x), len(levels))
        out_s = np.concatenate(parts_s, axis=0).reshape(shape)
        out_f = np.concatenate(parts_f, axis=0).reshape(shape)
        out_s[nan] = np.nan
        out_f[nan] = np.nan
        return out_s, out_f

    def _function_quantiles(
        self, fname: str, x: npt.NDArray, levels: list[float]
    ) -> npt.NDArray:
        nan = np.isnan(x)
        xs = np.where(nan, 0.0, x)
        with np.errstate(all="ignore"):
            exact = None
            if fname != "df":
                exact = self._monotone(
                    lambda pts: self._sub(pts)._components(fname, xs), levels
                )
            if exact is not None:
                out = exact
            else:
                out = self._chunks(
                    fname,
                    xs,
                    lambda v: np.asarray(
                        self.posterior.wquantile(v, levels)
                    ).T,
                ).T
        out = np.asarray(out, dtype=float).reshape(len(x), len(levels))
        out[nan] = np.nan
        return out

    @keeps_query_shape
    def quantile_cri(
        self,
        p: npt.ArrayLike,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        point: bool = False,
    ) -> npt.NDArray:
        """
        The credible interval on a quantile (a B-life: ``p=0.1`` for B10):
        the range in which the population's B-life lies with posterior
        probability ``1 - alpha_ci``. ``point=True`` gives its posterior
        median, the best single guess at the B-life.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> model.quantile_cri(0.1).round(1)
        array([12.9, 81.1])
        """
        check_alpha_ci(alpha_ci)
        u = np.asarray(p, dtype=float)
        levels = [0.5] if point else _levels(alpha_ci, bound)
        outside = warn_outside_unit_interval(u)
        out = np.full((len(u), len(levels)), np.nan)
        for i, ui in enumerate(u):
            if outside[i] or np.isnan(ui):
                continue

            def g(pts: npt.NDArray, ui: float = ui) -> npt.NDArray:
                th = {
                    n: pts[:, j]
                    for j, n in enumerate(self.posterior.parameter_names)
                }
                with np.errstate(all="ignore"):
                    return np.asarray(
                        quantity_at(self.dist, ("q", ui), th), dtype=float
                    )[:, None]

            exact = self._monotone(g, levels)
            if exact is not None:
                out[i] = exact[0]
                continue
            vals = g(self.posterior.points)[:, 0]
            out[i] = self.posterior.wquantile(vals, levels)
        if point:
            return out[..., 0]
        return _shape_bound(out, bound)

    def mean_cri(
        self, alpha_ci: float = 0.05, bound: str = "two-sided"
    ) -> npt.NDArray:
        """
        The credible interval on the population's mean life. An end is
        infinite where the posterior gives that much probability to
        parameters with an infinite mean.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> model.mean_cri().round(0)
        array([122., 770.])
        """
        check_alpha_ci(alpha_ci)
        levels = _levels(alpha_ci, bound)
        exact = self._monotone(
            lambda pts: self._sub(pts)._component_means()[:, None], levels
        )
        if exact is not None:
            out = exact[0]
        else:
            m = self._component_means()
            out = self.posterior.wquantile(m, levels)
        out = np.asarray(out, dtype=float)
        return out if bound == "two-sided" else out[0]

    def param_cri(
        self,
        name: str | None = None,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
    ) -> npt.NDArray:
        """
        The credible interval on a parameter (by name; every parameter of
        :attr:`parameter_names` and the extras, one row each, by default).

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> model.param_cri("failure_rate").round(5)
        array([0.0013 , 0.00819])
        """
        check_alpha_ci(alpha_ci)
        levels = _levels(alpha_ci, bound)
        if name is None:
            names = self.parameter_names + list(self.extras)
            rows = [self.param_cri(n, alpha_ci, bound) for n in names]
            return np.vstack(rows) if bound == "two-sided" else np.hstack(rows)
        out = np.asarray(self.posterior.quantile(name, levels), dtype=float)
        return out if bound == "two-sided" else out[0]

    def cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses: a Bayesian fit has credible intervals, not confidence
        bounds; use :meth:`cri`."""
        raise ValueError(
            "A Bayesian fit has credible intervals, not confidence bounds: "
            "use cri(x, on=...) (and quantile_cri, mean_cri, param_cri). "
            f"For confidence bounds fit with {self.dist.name}.fit(...)."
        )

    def quantile_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses, pointing to :meth:`quantile_cri`."""
        raise ValueError(
            "A Bayesian fit has credible intervals: use quantile_cri(p)."
        )

    def mean_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses, pointing to :meth:`mean_cri`."""
        raise ValueError(
            "A Bayesian fit has credible intervals: use mean_cri()."
        )

    def param_cb(self, *args: Any, **kwargs: Any) -> Any:
        """Refuses, pointing to :meth:`param_cri`."""
        raise ValueError(
            "A Bayesian fit has credible intervals: use param_cri(name)."
        )

    # ------------------------------------------------------------------
    # Workflow
    # ------------------------------------------------------------------
    def update(
        self,
        x: Any = None,
        c: Any = None,
        n: Any = None,
        t: Any = None,
        *,
        tl: Any = None,
        tr: Any = None,
        xl: Any = None,
        xr: Any = None,
        replace: bool = False,
        method: str | None = None,
    ) -> BayesianParametric:
        """
        The posterior with more data: exact, the original prior times the
        likelihood of all the data, so updating in steps gives the same
        posterior as fitting everything at once.

        Parameters
        ----------
        x, c, n, t, tl, tr, xl, xr
            The new data, as for ``fit`` (``x`` may be a ``SurpyvalData``).
        replace : bool, optional
            ``False`` (the default) adds the new rows to the old.
            ``True`` takes them as the whole current record in place of
            the old data: use it when units that were running are still
            running (or have since failed), so that no unit counts twice.
        method : str, optional
            The engine; by default the one used before.

        Examples
        --------
        >>> import surpyval as sp
        >>> prior = {"failure_rate": sp.Gamma.from_params([2.0, 500.0])}
        >>> q1 = sp.Exponential.fit_bayes([100, 250], priors=prior)
        >>> both = q1.update([400])
        >>> once = sp.Exponential.fit_bayes([100, 250, 400], priors=prior)
        >>> bool(abs(both.mean() - once.mean()) < 1e-9)
        True
        """
        from surpyval.bayes.fitting import bayes_data
        from surpyval.bayes.fitting import fit as fit_bayes

        new = bayes_data(
            "update", x, c=c, n=n, t=t, tl=tl, tr=tr, xl=xl, xr=xr
        )
        if self.data is None and not replace:
            raise ValueError(
                "This model has no data to add to (it was built from "
                "draws without data); pass replace=True to fit the new data "
                "with its priors."
            )
        if replace or self.data is None:
            data = new
        else:
            data = _combine(self.data, new)
        free = self.diagnostics.get("free_parameters")
        fixed = {k: v for k, v in self.fixed.items()}
        if free is None:
            fixed = {}
        m = method or ("auto" if self.method == "conjugate" else self.method)
        if m == "draws":
            m = "auto"
        importance = m == "laplace" and bool(
            self.diagnostics.get("importance_requested", False)
        )
        model = fit_bayes(
            self.dist,
            data,
            priors=self.priors,
            offset=self.offset,
            lfp=self.lfp,
            zi=self.zi,
            fixed={
                k: v for k, v in fixed.items() if k not in self.priors.fixed()
            },
            method=m,
            importance=importance,
        )
        model.unit = self.unit
        return model

    def as_prior(
        self,
        weight: float = 1.0,
        param: Any = None,
        widen: float = 1.0,
    ) -> Any:
        """
        This posterior as the prior of another fit.

        With the data at hand, and the whole posterior wanted (no
        ``param``, no ``widen``), it is exact: this fit's priors times its
        data's likelihood raised to ``weight``. Otherwise it is a normal on
        the parameters' unconstrained scale fitted to the posterior (its
        covariance divided by ``weight`` and widened by ``widen``), and
        its description says so.

        Examples
        --------
        >>> import surpyval as sp
        >>> old = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> type(old.as_prior()).__name__
        'PriorSpec'
        """
        weight = float(weight)
        if not 0 < weight <= 1:
            raise ValueError(f"weight must be in (0, 1]; got {weight}.")
        if self.data is not None and param is None and widen == 1:
            spec = PriorSpec(self.priors.single, self.priors.joint)
            # the parameters the fit held with fixed= stay held: the old
            # data's likelihood was taken at those values
            for k, v in self.fixed.items():
                if k not in spec.single:
                    spec.single[k] = Fixed(v)
            spec.joint = spec.joint + [
                PowerPrior(
                    self.data,
                    weight,
                    dist=self.dist,
                    said=f"the earlier fit's data at weight {weight:g}",
                )
            ]
            return spec
        post = self.posterior
        ts = post.transforms or [
            Transform.for_bounds(b) for b in self._parameter_bounds()
        ]
        names = post.free_names
        phi = np.stack(
            [
                t.to_phi(post.points[:, post.parameter_names.index(n)])
                for t, n in zip(ts, names)
            ],
            axis=1,
        )
        w = post.weights
        mean = w @ phi
        cov = (phi - mean).T @ ((phi - mean) * w[:, None])
        cov = np.atleast_2d(cov) * widen**2 / weight
        said = (
            f"a normal summary of an earlier Bayesian {self.dist.name} fit,"
            f" weight {weight:g}"
            + (f", widened x{widen:g}" if widen != 1 else "")
        )
        if param is None:
            return MultivariateNormal(names, mean, cov, said)
        wanted = [param] if isinstance(param, str) else list(param)
        idx = [names.index(p) for p in wanted]
        if len(idx) == 1:
            i = idx[0]
            return NormalOnScale(
                loc=float(mean[i]),
                scale=float(np.sqrt(cov[i, i])),
                kind=ts[i].kind,
                said=f"{wanted[0]} from {said}",
            )
        return MultivariateNormal(
            wanted, mean[idx], cov[np.ix_(idx, idx)], said
        )

    # ------------------------------------------------------------------
    # Comparisons
    # ------------------------------------------------------------------
    @property
    def mle(self) -> Any:
        """The maximum-likelihood fit to the same data (None where it
        fails or there are no data)."""
        if not self._mle_known:
            from surpyval.bayes.fitting import _mle_start

            if self.data is None:
                self._mle_fit = None
            elif self.dist.discrete:
                # (a Bernoulli, of outcomes that were seen: the share of 1s)
                self._mle_fit = self.dist.fit(self.data.x, n=self.data.n)
            else:
                self._mle_fit = _mle_start(
                    self.dist,
                    self.data,
                    self.offset,
                    self.lfp,
                    self.zi,
                    self.fixed,
                )
            self._mle_known = True
        return self._mle_fit

    def compare(self, alpha_ci: float = 0.05) -> Comparison:
        """
        The prior, the maximum-likelihood fit (with its confidence
        interval) and the posterior, side by side for each parameter: what
        the prior did, and how much came from the data.

        Examples
        --------
        >>> import numpy as np
        >>> import surpyval as sp
        >>> x = np.r_[2100, 3400, 4050, np.linspace(1500, 6000, 37)]
        >>> c = np.r_[0, 0, 0, np.ones(37)]
        >>> model = sp.Weibull.fit_bayes(
        ...     x, c, priors={"beta": sp.prior.around(2, between=(1.5, 3))})
        >>> table = model.compare().table
        >>> sorted(table)
        ['alpha', 'beta']
        """
        check_alpha_ci(alpha_ci)
        bound = self._bound()
        mle = self.mle
        rows = {}
        for name in bound.free_names:
            t = bound.transforms[bound.names.index(name)]
            prior_iv = prior_interval_text(bound, name, t, alpha_ci)
            mle_val = mle_iv = None
            if mle is not None:
                try:
                    if name in self.dist.parameter_names:
                        mle_val = float(
                            mle.params[self.dist.parameter_names.index(name)]
                        )
                    else:
                        mle_val = float(getattr(mle, name))
                    iv = _mle_interval(mle, name, alpha_ci)
                    mle_iv = (float(iv[0]), float(iv[1]))
                except (ValueError, AttributeError, KeyError):
                    pass
            post_iv = tuple(
                float(v)
                for v in self.posterior.quantile(
                    name, [alpha_ci / 2, 1 - alpha_ci / 2]
                )
            )
            rows[name] = {
                "prior": bound.descriptions.get(name, Flat().describe(t)),
                "prior_interval": prior_iv,
                "mle": mle_val,
                "mle_interval": mle_iv,
                "posterior_median": float(self.posterior.quantile(name, 0.5)),
                "posterior_interval": post_iv,
            }
        return Comparison(rows, alpha_ci)

    def _quantity_draws(
        self, on: str, p: float | None, x: float | None
    ) -> tuple[npt.NDArray, npt.NDArray, str]:
        th = self._theta()
        if on == "qf":
            assert p is not None
            v = quantity_at(self.dist, ("q", p), th)
            label = f"{p:.0%} quantile (B{100 * p:g} life)"
        elif on in ("sf", "ff"):
            assert x is not None
            v = quantity_at(self.dist, ("R" if on == "sf" else "F", x), th)
            label = f"{'reliability' if on == 'sf' else 'failure probability'}"
            label += f" at {fmt(x)}"
        elif on == "mean":
            v = self._component_means()
            label = "mean life"
        elif on in self.posterior.parameter_names:
            v = th[on]
            label = on
        else:
            raise ValueError(
                "on must be 'qf' (with p=), 'sf' or 'ff' (with x=), "
                f"'mean', or a parameter name; got {on!r}."
            )
        return (
            np.asarray(v, dtype=float),
            self.posterior.weights,
            label,
        )

    def compare_to(
        self,
        other: Any,
        on: str = "sf",
        p: float = 0.10,
        x: float | None = None,
    ) -> Comparison2:
        """
        The posterior probability that this model's quantity is greater
        than the other model's: for example that this design's B10 life
        is longer than the old one's.

        Parameters
        ----------
        other : BayesianParametric or Parametric
            Another Bayesian fit (its posterior is taken as independent of
            this one's), or a maximum-likelihood fit with a covariance
            (its estimate of the quantity is taken as normal on the log
            scale, or the quantity's own scale where it can be negative,
            with its delta-method standard error: the large-sample
            posterior under a flat prior).
        on : str, optional
            ``"sf"`` (the default) or ``"ff"`` at ``x``; ``"qf"``, a
            quantile, with ``p`` (``on="qf", p=0.10`` for the B10 life);
            ``"mean"``; or a parameter name. ``"R"`` and ``"F"`` are
            accepted spellings of ``"sf"`` and ``"ff"`` (unless the
            distribution has a parameter of that name).
        p : float, optional
            The quantile's probability. Defaults to 0.10.
        x : float, optional
            The time for ``on="sf"`` or ``"ff"``.

        Returns
        -------
        Comparison2
            ``probability``, the assumption used and a plain summary.

        Examples
        --------
        >>> import surpyval as sp
        >>> prior = {"failure_rate": sp.Gamma.from_params([2.0, 500.0])}
        >>> new = sp.Exponential.fit_bayes([300, 450, 800], priors=prior)
        >>> old = sp.Exponential.fit_bayes([100, 250, 400], priors=prior)
        >>> round(new.compare_to(old, on="qf", p=0.10).probability, 2)
        0.78
        """
        if on in ("R", "F") and on not in self.posterior.parameter_names:
            on = {"R": "sf", "F": "ff"}[on]
        if on in ("sf", "ff") and x is None:
            raise ValueError(
                f"on={on!r} needs the time x=; for a B-life use on='qf' "
                "with p= (p=0.10 for B10)."
            )
        a, wa, label = self._quantity_draws(on, p, x)
        a = np.where(np.isnan(a), np.inf, a)
        if isinstance(other, BayesianParametric):
            b, wb, _ = other._quantity_draws(on, p, x)
            b = np.where(np.isnan(b), np.inf, b)
            order = np.argsort(b, kind="stable")
            bs, cw = b[order], np.cumsum(wb[order])
            # P(B < a) + half of P(B == a), for each a
            lo = np.searchsorted(bs, a, side="left")
            hi = np.searchsorted(bs, a, side="right")
            below = np.where(lo > 0, cw[np.maximum(lo - 1, 0)], 0.0)
            upto = np.where(hi > 0, cw[np.maximum(hi - 1, 0)], 0.0)
            prob = float(wa @ (0.5 * (below + upto)))
            assumption = (
                "the two posteriors taken as independent (separate data)"
            )
        else:
            est, se, log_scale = _mle_quantity(other, on, p, x)
            with np.errstate(all="ignore"):
                if log_scale:
                    z = (np.log(a) - np.log(est)) / se
                else:
                    z = (a - est) / se
            z = np.where(np.isnan(z), np.inf, z)
            prob = float(wa @ stats.norm.cdf(z))
            assumption = (
                "the other model's estimate taken as normal on the "
                + ("log" if log_scale else "natural")
                + " scale with its delta-method standard error (its "
                "large-sample posterior under a flat prior), independent "
                "of this posterior"
            )
        return Comparison2(prob, label, assumption)

    def waic(self) -> Any:
        """
        The widely applicable information criterion (WAIC, Watanabe 2010):
        the expected log predictive density of a new observation,
        estimated from the posterior, as ``lppd - p_waic``.

        ``lppd`` is each data row's log posterior predictive density and
        ``p_waic`` the posterior variance of its log-likelihood (the
        effective number of parameters); a row with count ``n`` is ``n``
        units, and every row enters through its own likelihood term
        (censored, interval, truncated). Conjugate fits are in closed
        form; the others are weighted sums over the posterior's points.
        Warns when a row's ``p_waic`` term is above 0.4, where WAIC is
        unreliable and :meth:`loo` should be used.

        Returns
        -------
        PredictiveCriterion
            ``elpd``, ``se``, ``p``, ``ic`` (``-2 elpd``, on AIC's scale),
            ``pointwise`` and ``p_pointwise``. See "Comparing fits: WAIC
            and leave-one-out" in the Bayesian fitting guide.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(40, 1000, 2.5, random_state=1).round()
        >>> model = sp.Weibull.fit_bayes(
        ...     x, priors={"beta": sp.prior.around(2, between=(1, 4))})
        >>> res = model.waic()
        >>> round(res.elpd, 2), round(res.p, 2)
        (-295.02, 1.55)
        """
        from surpyval.bayes.criteria import waic

        return waic(self)

    def loo(self) -> Any:
        """
        Leave-one-out cross-validation: the expected log predictive
        density of a new observation, as the sum over the data's units of
        ``log p(y_i | y_-i)``, the density of each unit given the others.

        It is computed from the one posterior, without refitting, by
        ``p(y_i | y_-i) = 1 / E[1 / p(y_i | theta)]``:

        - a conjugate fit in closed form;
        - a grid or Laplace fit by the grid's quadrature, with ``edge``,
          each row's share of its leave-one-out posterior in the grid's
          outermost cells (warns above 0.001: it may reach past the grid);
        - a fit from draws (:meth:`from_draws`) by Pareto-smoothed
          importance sampling (Vehtari et al. 2024), with each row's
          Pareto ``k`` (warns, counting the rows, above
          ``min(1 - 1/log10(S), 0.7)`` for ``S`` draws). The draws are
          taken as independent.

        Returns
        -------
        PredictiveCriterion
            ``elpd``, ``se``, ``p`` (``p_loo``), ``ic`` (``-2 elpd``),
            ``pointwise``, and ``pareto_k`` or ``edge``. Compare fits with
            :func:`surpyval.bayes.compare`.

        Examples
        --------
        >>> import surpyval as sp
        >>> x = sp.Weibull.random(40, 1000, 2.5, random_state=1).round()
        >>> model = sp.Weibull.fit_bayes(
        ...     x, priors={"beta": sp.prior.around(2, between=(1, 4))})
        >>> res = model.loo()
        >>> res.method, round(res.elpd, 2), round(res.se, 2)
        ('quadrature', -295.03, 3.68)
        >>> int(res.flagged.size)
        0
        """
        from surpyval.bayes.criteria import loo

        return loo(self)

    # ------------------------------------------------------------------
    # Checks and summaries
    # ------------------------------------------------------------------
    def prior_check(self) -> PriorCheck:
        """What this model's prior says before any data (see
        ``prior.check``)."""
        if self.data is None and self.method != "draws":
            return PriorCheck(self)
        from surpyval.bayes.fitting import prior_model

        return prior_model(
            self.dist,
            self.priors,
            _bounds_data=self.data,
            offset=self.offset,
            lfp=self.lfp,
            zi=self.zi,
            fixed={
                k: v
                for k, v in self.fixed.items()
                if k not in self.priors.fixed()
            }
            or None,
        ).prior_check()

    def _warn_conflicts(self) -> None:
        bound = self._bound()
        msgs = []
        for name, p in self.priors.single.items():
            if p.is_fixed or not p.proper:
                continue
            t = bound.transforms[bound.names.index(name)]
            iv = prior_interval_text(bound, name, t, 0.01)
            if iv is None:
                continue
            med = float(self.posterior.quantile(name, 0.5))
            if not iv[0] <= med <= iv[1]:
                iv90 = prior_interval_text(bound, name, t, 0.1)
                assert iv90 is not None
                msgs.append(
                    f"{name} (prior 90% interval {fmt(iv90[0])}-"
                    f"{fmt(iv90[1])}; the posterior median is {fmt(med)})"
                )
        if msgs:
            warnings.warn(
                "The data disagree with the prior on "
                + "; ".join(msgs)
                + ". Neither is taken as right: check the prior "
                "(prior.check) and the data, and compare() the two.",
                stacklevel=caller_stacklevel(),
            )

    def summary(self, alpha_ci: float = 0.05) -> str:
        """The fit in plain words: the data, the priors, the posterior's
        medians and credible intervals, a B-life and the mean life, what
        the prior did against the maximum-likelihood fit, and how the
        posterior was computed."""
        check_alpha_ci(alpha_ci)
        return _summary(self, alpha_ci)

    def __repr__(self) -> str:
        return self.summary()

    # ------------------------------------------------------------------
    # Plots
    # ------------------------------------------------------------------
    def plot(
        self,
        heuristic: str = "Fleming-Harrington",
        plot_bounds: bool = True,
        alpha_ci: float = 0.05,
        ax: Any = None,
        plot_mle: bool = True,
        show_censored: bool = False,
        color: Any = None,
        label: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """
        A probability plot: the data at their plotting positions, the
        predictive curve, its credible band (``plot_bounds``) and, dashed,
        the maximum-likelihood fit (``plot_mle``), so what the prior did is
        visible at a glance.

        Examples
        --------
        >>> import matplotlib.pyplot as plt
        >>> import surpyval as sp
        >>> model = sp.Weibull.fit_bayes(
        ...     [2100, 3400, 4050, 5000, 5000], c=[0, 0, 0, 1, 1],
        ...     priors={"beta": sp.prior.around(2, between=(1.5, 3))})
        >>> ax = model.plot()
        >>> plt.close("all")
        """
        check_alpha_ci(alpha_ci)
        from surpyval.bayes.plotting import probability_plot

        return probability_plot(
            self,
            heuristic,
            plot_bounds,
            alpha_ci,
            ax,
            plot_mle,
            show_censored,
            color,
            label,
            **kwargs,
        )

    def plot_posterior(self, fig: Any = None) -> Any:
        """
        Each parameter's prior (dashed, where it has a density of its own)
        and posterior (filled), and with two free parameters their joint
        posterior's contours with the maximum-likelihood fit marked.

        Examples
        --------
        >>> import matplotlib.pyplot as plt
        >>> import surpyval as sp
        >>> model = sp.Weibull.fit_bayes(
        ...     [2100, 3400, 4050, 5000, 5000], c=[0, 0, 0, 1, 1],
        ...     priors={"beta": sp.prior.around(2, between=(1.5, 3))})
        >>> fig = model.plot_posterior()
        >>> plt.close("all")
        """
        from surpyval.bayes.plotting import posterior_plot

        return posterior_plot(self, fig)

    # ------------------------------------------------------------------
    # Saving
    # ------------------------------------------------------------------
    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_log_post"] = None
        state.pop("_ptable", None)
        state.pop("_ff_top", None)
        post = copy(state["posterior"])
        post.log_density_fn = None
        state["posterior"] = post
        return state

    def __setstate__(self, state: dict) -> None:
        self.__dict__.update(state)
        self._attach_density()

    def to_dict(self) -> dict:
        """
        A strict-JSON dictionary of the model: the distribution, the
        priors, the data, the method and its settings, and the posterior
        itself, so a restored model predicts exactly as this one without
        recomputing. ``surpyval.from_dict`` reads it.

        Examples
        --------
        >>> import surpyval as sp
        >>> model = sp.Exponential.fit_bayes(
        ...     [100, 250, 400], priors={"failure_rate":
        ...         sp.Gamma.from_params([2.0, 500.0])})
        >>> again = sp.from_dict(model.to_dict())
        >>> bool(again.sf(100) == model.sf(100))
        True
        """
        import surpyval

        diag = {
            k: (float(v) if isinstance(v, (np.floating, np.integer)) else v)
            for k, v in self.diagnostics.items()
        }
        if self._log_z is not None:
            diag["log_z"] = float(self._log_z)
        out = {
            "model": self.model_tag,
            "distribution": self.dist.name,
            "offset": self.offset,
            "lfp": self.lfp,
            "zi": self.zi,
            "fixed": self.fixed,
            "method": self.method,
            "priors": self.priors.to_dict(),
            "data": None if self.data is None else self.data.to_dict(),
            "posterior": self.posterior.to_dict(),
            "log_evidence": (
                None
                if not np.isfinite(self.log_evidence)
                else self.log_evidence
            ),
            "diagnostics": _jsonable(diag),
            "exact": self._exact,
            "surpyval_version": surpyval.__version__,
        }
        return stamp_schema(out)

    @classmethod
    def from_dict(cls, model_dict: dict) -> BayesianParametric:
        """Rebuild a model from :meth:`to_dict`."""
        import surpyval

        require_model_tag(model_dict, cls.model_tag, "a Bayesian fit")
        dist = getattr(surpyval, model_dict["distribution"])
        data = (
            None
            if model_dict.get("data") is None
            else SurpyvalData.from_dict(model_dict["data"])
        )
        ev = model_dict.get("log_evidence")
        model = cls(
            dist,
            Posterior.from_dict(model_dict["posterior"]),
            data=data,
            priors=PriorSpec.from_dict(model_dict["priors"]),
            offset=model_dict["offset"],
            lfp=model_dict["lfp"],
            zi=model_dict["zi"],
            fixed=model_dict.get("fixed"),
            method=model_dict["method"],
            log_evidence=float("nan") if ev is None else float(ev),
            diagnostics=saved_diagnostics(model_dict.get("diagnostics")),
            exact=model_dict.get("exact"),
        )
        # (saved among the diagnostics, but not one of the fit's)
        lz = model.diagnostics.pop("log_z", None)
        model._log_z = None if lz is None else float(lz)
        model.unit = model_dict.get("unit")
        return model


def saved_diagnostics(diagnostics: dict | None) -> dict:
    """A fit's saved ``diagnostics``. SurPyval 0.34 and earlier wrote a
    ``log_evidence`` that is not defined (``nan``: a prior is flat) as a
    plain ``null``, which is read as the ``nan`` it was."""
    out = dict(diagnostics or {})
    if "log_evidence" in out and out["log_evidence"] is None:
        out["log_evidence"] = float("nan")
    return out


def _jsonable(v: Any) -> Any:
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, np.ndarray):
        return _jsonable(v.tolist())
    if isinstance(v, (np.floating, float)):
        # (a non-finite one is recorded by ``stamp_schema``)
        return float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def _combine(a: SurpyvalData, b: SurpyvalData) -> SurpyvalData:
    """The rows of two datasets together. Only ``x``, ``c``, ``n`` and
    ``t`` (and the unit) are carried, so data holding anything more
    (weights, covariates, event types, ...) is refused here rather than
    dropped."""
    from surpyval.bayes.fitting import bayes_data

    for d in (a, b):
        bayes_data("Combining data for a Bayesian fit", d)
    ua, ub = getattr(a, "unit", None), getattr(b, "unit", None)
    from surpyval.utils.units import same_unit

    if ua is not None and ub is not None and not same_unit(ua, ub):
        raise ValueError(
            f"The old data's ages are in {ua!r} and the new data's in "
            f"{ub!r}: convert one so both are in the same unit."
        )

    def two(d: SurpyvalData) -> npt.NDArray:
        x = np.asarray(d.x, dtype=float)
        return np.c_[x, x] if x.ndim == 1 else x

    x = np.vstack([two(a), two(b)])
    c = np.r_[a.c, b.c]
    n = np.r_[a.n, b.n]
    t = np.vstack([a.t, b.t])
    if np.all(x[:, 0] == x[:, 1]):
        x = x[:, 0]
    return SurpyvalData(x=x, c=c, n=n, t=t, unit=ua if ua is not None else ub)


def prior_interval_text(
    bound: Any, name: str, t: Transform, alpha: float
) -> tuple[float, float] | None:
    """The equal-tailed prior interval of one parameter where its prior is
    given on it alone."""
    p = bound.spec.single.get(name)
    if isinstance(p, NormalOnScale):
        m, s = p._resolved(t)
        z = stats.norm.ppf(1 - alpha / 2)
        # (sorted: an offset's scale runs downwards from its upper bound)
        a, b = sorted(
            (float(t.to_theta(m - z * s)), float(t.to_theta(m + z * s)))
        )
        return (a, b)
    if isinstance(p, DistributionPrior):
        q = np.asarray(p.model.qf([alpha / 2, 1 - alpha / 2]), dtype=float)
        return (float(q[0]), float(q[1]))
    for j in bound.spec.joint:
        if isinstance(j, MultivariateNormal) and name in (j.names or []):
            i = j.names.index(name)  # type: ignore[union-attr]
            m, s = j.mean[i], np.sqrt(j.cov[i, i])
            z = stats.norm.ppf(1 - alpha / 2)
            a, b = sorted(
                (float(t.to_theta(m - z * s)), float(t.to_theta(m + z * s)))
            )
            return (a, b)
    return None


def _mle_quantity(
    other: Any, on: str, p: float | None, x: float | None
) -> tuple[float, float, bool]:
    """(estimate, standard error, on the log scale) of a quantity of a
    maximum-likelihood model, by the delta method on its covariance."""
    if not hasattr(other, "covariance") or not hasattr(other, "dist"):
        raise ValueError(
            "compare_to takes another Bayesian fit or a maximum-likelihood "
            f"fit with a covariance; got {type(other).__name__}."
        )
    if getattr(other, "offset", False):
        raise ValueError(
            "An offset model's covariance leaves out its offset, so its "
            "quantities have no standard error to compare with; fit it with "
            "fit_bayes and compare the two Bayesian fits."
        )
    try:
        cov = np.asarray(other.covariance(), dtype=float)
    except ValueError as e:
        raise ValueError(
            f"The other model has no covariance ({e}); fit it with "
            "fit_bayes and compare the two Bayesian fits."
        ) from None
    names, _ = _names_of(other)
    vals = np.array([_value_of(other, n) for n in names], dtype=float)

    def q(v: npt.NDArray) -> float:
        th = {n: np.atleast_1d(v[i]) for i, n in enumerate(names)}
        if on == "qf":
            return float(np.ravel(quantity_at(other.dist, ("q", p), th))[0])
        if on in ("sf", "ff"):
            kind = "R" if on == "sf" else "F"
            return float(np.ravel(quantity_at(other.dist, (kind, x), th))[0])
        if on == "mean":
            return float(np.ravel(quantity_at(other.dist, ("mean",), th))[0])
        if on in names:
            return float(v[names.index(on)])
        raise ValueError(f"The other model has no {on!r}.")

    est = q(vals)
    grad = np.zeros(len(vals))
    for i in range(len(vals)):
        h = 1e-6 * max(abs(vals[i]), 1e-8)
        up, dn = vals.copy(), vals.copy()
        up[i] += h
        dn[i] -= h
        grad[i] = (q(up) - q(dn)) / (2 * h)
    var = float(grad @ cov[: len(vals), : len(vals)] @ grad)
    log_scale = est > 0 and on not in ("sf", "ff")
    if log_scale:
        se = np.sqrt(var) / est
    else:
        se = np.sqrt(var)
    if not se > 0:
        raise ValueError(
            "The other model's quantity has no standard error (zero "
            "variance); it cannot be compared as uncertain."
        )
    return est, float(se), log_scale


def _names_of(model: Any) -> tuple[list[str], Any]:
    names = list(model.dist.parameter_names)
    if getattr(model, "lfp", False):
        names.append("lfp_p")
    if getattr(model, "zi", False):
        names.append("f0")
    return names, None


def _value_of(model: Any, name: str) -> float:
    if name in model.dist.parameter_names:
        return float(model.params[model.dist.parameter_names.index(name)])
    return float(getattr(model, name))


class Comparison:
    """Prior, maximum likelihood and posterior side by side (from
    :meth:`BayesianParametric.compare`); ``table`` holds the numbers."""

    def __init__(self, table: dict, alpha_ci: float) -> None:
        self.table = table
        self.alpha_ci = alpha_ci

    def __repr__(self) -> str:
        lvl = f"{1 - self.alpha_ci:.0%}"
        lines = [f"Prior, maximum likelihood and posterior ({lvl} intervals)"]
        for name, r in self.table.items():
            lines.append(f"  {name}")
            pi = r["prior_interval"]
            lines.append(
                f"    prior       {r['prior']}"
                + (
                    f"; {lvl} {fmt(pi[0])} - {fmt(pi[1])}"
                    if pi is not None
                    else ""
                )
            )
            if r["mle"] is not None:
                mi = r["mle_interval"]
                ci = (
                    f" ({lvl} confidence interval {fmt(mi[0])} - "
                    f"{fmt(mi[1])})"
                    if mi is not None
                    else ""
                )
                lines.append(f"    max. lik.   {fmt(r['mle'])}{ci}")
            else:
                lines.append("    max. lik.   none (the fit fails)")
            po = r["posterior_interval"]
            lines.append(
                f"    posterior   {fmt(r['posterior_median'])} "
                f"({lvl} credible interval {fmt(po[0])} - {fmt(po[1])})"
            )
        return "\n".join(lines)


class Comparison2:
    """The posterior probability that one model's quantity exceeds
    another's (from :meth:`BayesianParametric.compare_to`)."""

    def __init__(self, probability: float, quantity: str, assumption: str):
        self.probability = float(probability)
        self.quantity = quantity
        self.assumption = assumption

    def __float__(self) -> float:
        return self.probability

    def __repr__(self) -> str:
        return (
            f"There is a {self.probability:.1%} chance that this model's "
            f"{self.quantity} is greater than the other's.\n"
            f"Assumption: {self.assumption}."
        )


class PriorCheck:
    """What a prior implies before any data (from ``prior.check``):
    ``table`` holds ``{quantity: (median, lower, upper)}`` at 90%,
    :meth:`rows` the same as plain rows at any level, and ``model`` is the
    prior as a model."""

    def __init__(self, model: BayesianParametric, alpha_ci: float = 0.1):
        self.model = model
        self.alpha_ci = alpha_ci
        levels = [0.5, alpha_ci / 2, 1 - alpha_ci / 2]
        self.table: dict[str, tuple[float, float, float]] = {
            name: (med, lo, hi)
            for name, _, (med, lo, hi) in self._quantiles(levels)
        }

    def _quantiles(self, levels: list[float]) -> list[tuple[str, str, list]]:
        """``(quantity, kind, its prior quantiles at levels)`` of each
        life quantity and then each free parameter."""
        model = self.model
        out: list[tuple[str, str, list]] = []
        for p, name in ((0.01, "B1"), (0.1, "B10"), (0.5, "B50")):
            values = [
                float(
                    model.quantile_cri(p, point=True)
                    if q == 0.5
                    else model.quantile_cri(p, alpha_ci=q, bound="lower")
                )
                for q in levels
            ]
            out.append((name, "life", values))
        if not model.dist.discrete:
            mean = model.posterior.wquantile(model._component_means(), levels)
            out.append(("mean", "life", [float(v) for v in mean]))
        for name in model.posterior.free_names:
            values = [float(v) for v in model.posterior.quantile(name, levels)]
            out.append((name, "parameter", values))
        return out

    def rows(
        self, alpha_ci: float = 0.1, bound: str = "two-sided"
    ) -> list[dict[str, Any]]:
        """
        The check as plain rows, one a quantity: the B1, B10 and B50
        lives and the mean, then each free parameter.

        Nothing is drawn at random: the same prior gives the same rows.

        Parameters
        ----------
        alpha_ci : float, optional
            1 minus the level of the prior interval. Default 0.1.
        bound : {'two-sided', 'lower', 'upper'}, optional
            ``'lower'`` and ``'upper'`` give the one end that the
            quantity is beyond with probability ``1 - alpha_ci``, and
            ``None`` for the other. Default ``'two-sided'``.

        Returns
        -------
        list of dict
            Each with ``"quantity"``, ``"kind"`` (``"life"`` or
            ``"parameter"``), ``"median"``, ``"lower"`` and ``"upper"``:
            what ``pandas.DataFrame`` takes.

        Examples
        --------
        >>> import surpyval as sp
        >>> check = sp.prior.check(
        ...     sp.Exponential,
        ...     {"failure_rate": sp.Gamma.from_params([3, 300])})
        >>> [row["quantity"] for row in check.rows()]
        ['B1', 'B10', 'B50', 'mean', 'failure_rate']
        >>> row = check.rows(alpha_ci=0.05, bound="upper")[-1]
        >>> row["kind"], row["lower"], round(row["upper"], 5)
        ('parameter', None, 0.02099)
        """
        check_alpha_ci(alpha_ci)
        check_option("bound", bound, _SIDES)
        tail = alpha_ci / 2 if bound == "two-sided" else alpha_ci
        return [
            {
                "quantity": name,
                "kind": kind,
                "median": med,
                "lower": None if bound == "upper" else lo,
                "upper": None if bound == "lower" else hi,
            }
            for name, kind, (med, lo, hi) in self._quantiles(
                [0.5, tail, 1 - tail]
            )
        ]

    def plot(self, ax: Any = None, k: int = 50, random_state: Any = 0) -> Any:
        """``k`` curves drawn from the prior on a probability plot."""
        from surpyval.bayes.plotting import prior_curves

        return prior_curves(self.model, ax, k, random_state)

    def __repr__(self) -> str:
        lvl = f"{1 - self.alpha_ci:.0%}"
        lines = [
            f"What the prior says before any data ({self.model.dist.name})",
            f"  {'':10}{'median':>12}   {lvl} prior interval",
        ]
        for k, (med, lo, hi) in self.table.items():
            lines.append(f"  {k:10}{fmt(med):>12}   {fmt(lo)} - {fmt(hi)}")
        return "\n".join(lines)


def _summary(model: BayesianParametric, alpha_ci: float) -> str:
    lvl = f"{1 - alpha_ci:.0%}"
    unit = f" {model.unit}" if model.unit else ""
    lines = []
    head = f"{model.dist.name}: Bayesian fit"
    # Draws made elsewhere (from_draws): the priors are what was said, if
    # anything, not a flat prior SurPyval chose
    draws = getattr(model, "method", None) == "draws"
    if model.data is not None:
        n = np.asarray(model.data.n)
        c = np.asarray(model.data.c)
        total = int(n.sum())
        failed = int(n[c == 0].sum())
        running = int(n[c == 1].sum())
        other = total - failed - running
        words = f"{total} items ({failed} failed, {running} running"
        if model.dist.discrete:
            # (a Bernoulli's data are outcomes, 1 or 0, and no lives)
            ones = int(n[np.asarray(model.data.x) == 1].sum())
            words = f"{total} outcomes ({ones} of 1, {total - ones} of 0"
        elif other:
            words += f", {other} left or interval censored"
        head += f", {words})"
        if np.isfinite(np.asarray(model.data.t)).any():
            head += ", truncated"
    elif draws:
        head = f"{model.dist.name}: Bayesian model from draws given"
    else:
        head += " of the prior alone (no data)"
    lines.append(head)
    try:
        bound = model._bound()
        descr = bound.descriptions
        flat = bound.flat_names
        tmap = dict(zip(bound.names, bound.transforms))
    except ValueError:
        descr, flat, tmap = {}, [], {}
    first = True
    shown_joint = set()
    for name in model.posterior.free_names:
        if name in descr:
            d = descr[name]
            if d in shown_joint:
                continue
            if not model.priors.single.get(name):
                shown_joint.add(d)
                text = d
            else:
                text = f"{name} {d}"
        elif name in flat and draws:
            text = f"{name}: from the draws given (no prior recorded)"
        elif name in flat:
            t = tmap.get(name)
            scale = t.scale_name if t is not None else "its own scale"
            text = (
                f"{name}: no prior given; flat on {scale} (the data alone "
                "identify it)"
            )
        else:
            text = f"{name}: from the draws given"
        lines.append(("Prior:      " if first else "            ") + text)
        first = False
    for j in model.priors.joint:
        if j.is_likelihood:
            lines.append(
                ("Prior:      " if first else "            ") + j.describe()
            )
            first = False
    for k, v in model.fixed.items():
        lines.append(f"            {k}: fixed at {fmt(v)}")
    lines.append(f"Posterior   {'median':>10}   {lvl} credible interval")
    for name in model.posterior.free_names:
        lo, med, hi = model.posterior.quantile(
            name, [alpha_ci / 2, 0.5, 1 - alpha_ci / 2]
        )
        lines.append(f"  {name:<10}{fmt(med):>10}   {fmt(lo)} - {fmt(hi)}")
    life = float(model.dist.support[0]) == 0
    lab = "B10 life" if life else "10% point"
    if model.dist.discrete:
        # (a quantile and a mean of a 0 or a 1 say nothing that p does not)
        lines += _what_the_prior_did(model, alpha_ci)
        lines.append(_how_computed(model))
        return "\n".join(lines)
    with ignoring_warnings():
        try:
            b10 = float(model.quantile_cri(0.1, point=True))
            b_lo, b_hi = model.quantile_cri(0.1, alpha_ci=alpha_ci)
            lines.append(
                f"{lab:<12}{fmt(b10):>10}{unit}   {fmt(b_lo)} - "
                f"{fmt(b_hi)}{unit}"
            )
        except ValueError:
            pass
        lo, med, hi = model.posterior.wquantile(
            model._component_means(), [alpha_ci / 2, 0.5, 1 - alpha_ci / 2]
        )
        lab = "Mean life" if life else "Mean"
        lines.append(
            f"{lab:<12}{fmt(med):>10}{unit}   {fmt(lo)} - {fmt(hi)}{unit}"
        )
    lines += _what_the_prior_did(model, alpha_ci)
    lines.append(_how_computed(model))
    return "\n".join(lines)


def _mle_interval(mle: Any, name: str, alpha_ci: float) -> npt.NDArray:
    """The confidence interval on the parameter ``name`` of the
    maximum-likelihood fit ``mle``: Wald's, and of a Bernoulli's ``p`` the
    exact one, which there is where every outcome is the same."""
    method = "exact" if mle.dist.discrete else "wald"
    with ignoring_warnings():
        iv = mle.param_cb(name, alpha_ci=alpha_ci, method=method)
    return np.asarray(iv, dtype=float)


def _what_the_prior_did(model: BayesianParametric, alpha_ci: float) -> list:
    if model.data is None or model.method == "draws":
        return []
    mle = model.mle
    if mle is None:
        return [
            "The maximum-likelihood fit fails on these data, so the "
            "answer rests on the prior."
        ]
    lvl = f"{1 - alpha_ci:.0%}"
    parts = []
    notes = []
    try:
        bound = model._bound()
        flat = set(bound.flat_names)
    except ValueError:
        flat = set()
    for name in model.posterior.free_names:
        try:
            if name in model.dist.parameter_names:
                v = float(mle.params[model.dist.parameter_names.index(name)])
            else:
                v = float(getattr(mle, name))
            iv = _mle_interval(mle, name, alpha_ci)
        except (ValueError, AttributeError, KeyError):
            continue
        parts.append(f"{name} {fmt(v)} ({lvl} CI {fmt(iv[0])}-{fmt(iv[1])})")
        lo, hi = model.posterior.quantile(
            name, [alpha_ci / 2, 1 - alpha_ci / 2]
        )
        width = float(iv[1] - iv[0])
        if name in flat or not np.isfinite(width) or width <= 0:
            if name in flat:
                notes.append(f"{name} came from the data alone")
            continue
        change = 1 - (hi - lo) / width
        med = float(model.posterior.quantile(name, 0.5))
        if not iv[0] <= med <= iv[1]:
            notes.append(
                f"the prior moved {name} outside the maximum-likelihood "
                "interval"
            )
        elif change > 0.2:
            notes.append(
                f"the prior narrowed {name}'s interval by about "
                f"{100 * change:.0f}%"
            )
        else:
            notes.append(f"{name} came mostly from the data")
    if not parts:
        return []
    out = [
        "Compared with the maximum-likelihood fit: " + "; ".join(parts) + ";"
    ]
    if notes:
        out.append(", ".join(notes) + ".")
    return out


def _how_computed(model: Any) -> str:
    d = model.diagnostics
    if d.get("how"):
        return str(d["how"])
    if model.method == "conjugate":
        return f"Computed exactly in closed form ({d.get('case', '')})."
    if model.method == "grid":
        m = d.get("points_per_dim") or []
        grid = " x ".join(str(v) for v in m)
        err = d.get("integration_error", float("nan"))
        return (
            f"Computed exactly on two offset {grid} grids (integration "
            f"error < {max(float(err), 1e-4):.2%})."
        )
    if model.method == "laplace":
        k = d.get("pareto_k")
        if k is None:
            return (
                "Approximated by a normal at the posterior's peak "
                "(Laplace); with few failures this can be poor: check it "
                "with the grid."
            )
        how = (
            f"{d.get('draws')} draws reweighted towards the exact posterior "
            "(importance sampling)"
            if d.get("importance")
            else f"{d.get('draws')} draws"
        )
        if "second_pareto_k" in d:
            # (a strict target's: the draws kept are the second set)
            return (
                f"By {d.get('draws')} draws from a Student t, reweighted "
                "towards the exact posterior (Pareto k "
                f"{float(d['second_pareto_k']):.2f}; above 0.7 is refused). "
                "They agree to "
                f"{float(d['draws_apart']):.1%} of an interval's width with "
                "a first set, from the normal at the posterior's peak "
                f"(Laplace; Pareto k {float(k):.2f})."
            )
        return (
            "Approximated by a normal at the posterior's peak (Laplace), "
            f"{how}; checked against the exact posterior: Pareto k "
            f"{float(k):.2f} (below 0.5 good, above 0.7 poor), and "
            f"reweighting moves {d.get('shift_at')} by "
            f"{float(d.get('shift', 0.0)):.1%} of its interval's width: "
            f"{d.get('approximation')}."
        )
    return f"From {d.get('draws', len(model.posterior.weights))} draws."


def laplace_diagnostics(result: Any, bound: Any, importance: bool) -> dict:
    """The diagnostics of a Laplace engine's ``result`` for the fit whose
    priors are ``bound``: its checks against the exact posterior, and
    their verdict (``approximation``: good, usable or poor)."""
    from surpyval.bayes.engines.laplace import K_BAD, K_GOOD, SHIFT

    k = result.pareto_k
    quality = "good" if k <= K_GOOD else ("usable" if k <= K_BAD else "poor")
    j, pct = result.shift_at.split(":") if result.shift_at else ("0", "")
    shift_at = f"{bound.free_names[int(j)]}'s {pct}% point"
    if quality != "poor" and result.shift > SHIFT and not result.importance:
        quality = "poor"
    return {
        "method": "laplace",
        "free_parameters": list(bound.free_names),
        "draws": result.draws,
        "pareto_k": k,
        "shift": result.shift,
        "shift_at": shift_at,
        "approximation": quality,
        "importance": bool(result.importance),
        "importance_requested": bool(importance),
        "ess": result.ess,
        "log_z_laplace": result.log_z_laplace,
        "mode": [float(v) for v in bound.full_theta(result.mode)[0]],
        "ok": True,
        "approximate": True,
    }


def warn_laplace(d: dict) -> None:
    """Warn where a Laplace fit's checks (its ``diagnostics``, ``d``)
    fail, saying what to use instead."""
    from surpyval.bayes.engines.laplace import K_BAD, SHIFT

    k = float(d.get("pareto_k", 0.0))
    n_free = len(d.get("free_parameters", []))
    regression = d.get("regression", False)
    if n_free <= 3 and not regression:
        other = "method='grid' (exact for up to three free parameters)"
    else:
        other = "PyMC through surpyval.pymc for the exact posterior"
    if k > K_BAD:
        extra = (
            " Reweighting the draws (importance=True) cannot repair it."
            if d.get("importance_requested")
            else ""
        )
        warnings.warn(
            f"The Laplace approximation is poor for this fit: the Pareto "
            f"k of the exact posterior against the normal is {k:.2f} "
            f"(above {K_BAD}), so the posterior is far from normal on "
            f"the parameters' log scale (few failures, or a parameter "
            f"near a bound).{extra} Use {other}.",
            stacklevel=caller_stacklevel(),
        )
        return
    shift = float(d.get("shift", 0.0))
    if shift > SHIFT and not d.get("importance"):
        warnings.warn(
            f"The Laplace approximation is off for this fit: reweighting "
            f"its draws towards the exact posterior moves "
            f"{d.get('shift_at')} by {shift:.0%} of its 95% interval's "
            f"width (more than {SHIFT:.0%}), so the posterior is skewed "
            f"on the parameters' log scale. Refit with importance=True, "
            f"which corrects it, or use {other}.",
            stacklevel=caller_stacklevel(),
        )


def _normal_density(post: Posterior) -> Any:
    """The log density of a Laplace posterior's normal at points on the
    free parameters' own scales."""
    from surpyval.bayes.engines.laplace import normal_logpdf

    assert post.normal is not None
    mean = np.asarray(post.normal["mean"], dtype=float)
    cov = np.asarray(post.normal["cov"], dtype=float)

    def log_density(points: npt.NDArray) -> npt.NDArray:
        ts = post.transforms or []
        phi = np.stack(
            [t.to_phi(points[:, j]) for j, t in enumerate(ts)], axis=1
        )
        jac = sum(t.log_jacobian(phi[:, j]) for j, t in enumerate(ts))
        out: npt.NDArray = normal_logpdf(phi, mean, cov) - jac
        return out

    return log_density


# Temporary aliases for the names these helpers had before they became
# public. Remove them once the open branches that import the old names have
# landed.
_fmt = fmt
_prior_interval = prior_interval_text
