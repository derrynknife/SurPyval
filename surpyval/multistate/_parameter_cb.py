"""``param_cb`` of the parametric multi-state models: the bounds of one
transition's parameter.

Where every move's time is known the likelihood is a product of one factor
for each transition, so the Wald and likelihood-ratio bounds are those of the
transition's own model. Where the transitions are fitted together (moves in
windows, right-truncated units, states seen at visits) they are over the
likelihood of all of them. The bootstraps resample the subjects, each with
every row or visit it has, either way (:mod:`._bounds`).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from surpyval._bootstrap import check_refits
from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum


class TransitionParameterBounds:
    """The mixin that gives a parametric multi-state model ``param_cb``."""

    @wald_needs_a_maximum
    def param_cb(
        self: Any,
        name: str,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on one parameter, by its ``name`` in
        :attr:`parameter_names`, ``"<from> -> <to>: <parameter>"``.

        - ``method="wald"`` (the default): from the parameter's standard
          error, on a scale that keeps the interval in the parameter's
          range (the log of a positive one).
        - ``"lr"``: the profile likelihood ratio (Meeker and Escobar 1998,
          section 8.3): of the transition's own likelihood where every
          move's time is known, and otherwise of the whole model's, over
          every transition's parameters.
        - ``"bootstrap"`` and ``"bca"``: the percentile and BCa intervals
          of the refits' estimates, the subjects resampled with every row
          (or visit) they have. A refit without a move of the transition
          says nothing of its parameters, but that an Exponential's rate is
          0 there; it is left out for any other, and counted.

        Parameters
        ----------
        name : str
            The parameter.
        alpha_ci : float, optional
            The total tail probability. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            Two-sided bounds are ``[lower, upper]``.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As above.
        n_boot, random_state : optional
            The number of the bootstrap's refits and their seed (the refits
            are kept on the model, and shared with ``cb``).

        Returns
        -------
        numpy array
            ``[lower, upper]``, or the one bound, ``[value]``.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import Weibull
        >>> from surpyval.multistate import ParametricMultiState
        >>> rng = np.random.default_rng(1)
        >>> ill, dead = 10 * rng.weibull(2, 80), 15 * rng.weibull(1.5, 80)
        >>> x = np.minimum(np.minimum(ill, dead), 12)
        >>> to = np.where(ill < dead, "ill", "dead").astype(object)
        >>> to[x == 12] = None
        >>> model = ParametricMultiState.fit(
        ...     x, to, ["well"] * 80, dist=Weibull
        ... )
        >>> model.parameter_names[:2]
        ['well -> dead: alpha', 'well -> dead: beta']
        >>> model.param_cb("well -> ill: beta").round(2)
        array([1.77, 2.81])
        >>> model.param_cb("well -> ill: beta", method="lr").round(2)
        array([1.75, 2.78])
        """
        from surpyval.univariate.regression._aliasing import aliased_bound

        from . import _bounds

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        method = self._bound_method("param_cb", method)
        names = list(self.covariance_names)
        if name not in names:
            raise ValueError(
                f"Unknown parameter {name!r}; expected one of {names}"
            )
        warn_past_tested(alpha_ci, method)

        def check() -> None:
            if method == "lr":
                _bounds.likelihood_region(self)
            elif method != "wald":
                _bounds.check_rows(self, method)
                check_refits(n_boot, random_state)

        aliased = aliased_bound(self, name, bound, check)
        if aliased is not None:
            return aliased
        check()
        if method in ("bootstrap", "bca"):
            return self._resampled_param_cb(
                name, alpha_ci, bound, n_boot, random_state, method
            )
        if self._joint is None:
            h, own = self._own_parameter(name)
            out = self._models()[h].param_cb(
                own, alpha_ci=alpha_ci, bound=bound, method=method
            )
            return np.atleast_1d(np.asarray(out, dtype=float))
        if method == "lr":
            from surpyval._likelihood_ratio.profile import profile_bounds

            return profile_bounds(
                _bounds.likelihood_region(self), name, alpha_ci, bound
            )
        from surpyval.utils.linalg import wald_bound_on_support

        from ._joint import _bounds as ranges

        k = names.index(name)
        lower, upper = [b for m in self._models() for b in ranges(m)][k]
        return wald_bound_on_support(
            float(self._estimates()[k]),
            float(self.covariance()[k, k]),
            lower,
            upper,
            alpha_ci,
            bound,
            name=name,
            advice="method='lr' or method='bootstrap' does not need it",
        )

    def _own_parameter(self: Any, name: str) -> tuple[int, str]:
        """The position of the transition whose parameter ``name`` is, and
        its name in that transition's own model."""
        for h, (move, m) in enumerate(
            zip(self.transitions.transition_names(), self._models())
        ):
            for own in m.covariance_names:
                if name == f"{move}: {own}":
                    return h, own
        raise KeyError(name)

    def _resampled_param_cb(
        self: Any,
        name: str,
        alpha_ci: float,
        bound: str,
        n_boot: Any,
        random_state: Any,
        method: str,
    ) -> npt.NDArray:
        """The bootstrap's bounds on the parameter ``name``, a refit that
        leaves its transition out giving 0 for an Exponential's rate and
        nothing for any other parameter."""
        from . import _bounds

        h, own = self._own_parameter(name)
        pair, m = self.transitions.transitions[h], self._models()[h]
        k = list(m.covariance_names).index(own)
        none = 0.0 if _bounds.zero_at(m) == k else np.nan

        def value(fitted: Any) -> npt.NDArray:
            its = None if fitted is None else fitted.models.get(pair)
            if its is None:
                return np.array([none])
            return np.array([float(np.ravel(its._estimates())[k])])

        out = _bounds.bootstrap_bounds(
            self,
            value(self),
            value,
            alpha_ci,
            bound,
            n_boot,
            random_state,
            method,
            nan_skip=True,
            names=[name],
        )
        return np.atleast_1d(out[0])
