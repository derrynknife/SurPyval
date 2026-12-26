"""Confidence bounds on the cured share of the cure regressions.

The share that never fails at a covariate row is a falling function of one
of the distribution's parameters there: ``1 - lfp_p`` in the mixture-cure
model and ``exp(-theta)`` in the promotion-time one. A bound on the share is
therefore the bound on that parameter taken through the function, the lower
end of the one from the upper end of the other. For the likelihood-ratio
and the percentile bootstrap bounds that is the same interval as one worked
out on the share itself; for the Wald bound it is the interval worked out on
the parameter's link scale, which keeps the share inside (0, 1).
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.validation import (
    BOUNDS,
    check_alpha_ci,
    check_option,
    warn_past_tested,
)
from surpyval.utils.wald_maximum import wald_needs_a_maximum
from surpyval.utils.warnings import caller_stacklevel

if TYPE_CHECKING:
    import pandas as pd

#: The share of the failures in the last fifth of a study above which they were
#: still arriving when it ended. Of 200 simulated studies each (200 units, a
#: share of 0.3, promotion-time), those over it with 40, 60, 80 and 95% of F0
#: seen: 100, 88, 24 and 0% with a Weibull shape of 2; 100, 100, 99 and 26%
#: with 3.5; 20, 2, 0 and 0% with 1. So no warning is no assurance, least of
#: all with a hazard that does not rise. (The share of F0 seen by the *fit*
#: is no guide: the bounds that miss are of the fits that look complete.)
_LATE = 0.15

#: The side of the parameter that bounds the share from the side asked for.
_OTHER_SIDE = {"two-sided": "two-sided", "lower": "upper", "upper": "lower"}


class CuredShareBounds:
    """``cure_probability_cb`` for a cure model that names its parameter
    (``_cure_parameter``) and says what share of the units it leaves cured
    (``_cured_from_link``)."""

    #: The parameter the cured share is read from, and the share in words.
    _cure_parameter: str
    _cure_words: str

    if TYPE_CHECKING:
        _parameter_at_rows_cb: Any
        distribution: Any

    def _cured_from_value(self, value: npt.NDArray) -> npt.NDArray:
        """The cured share where the parameter is ``value``."""
        raise NotImplementedError

    def _cured_from_link(self, eta: npt.NDArray) -> npt.NDArray:
        """The cured share where the parameter is ``eta`` on its link's
        scale."""
        raise NotImplementedError

    def _wald_cure_problem(self) -> str | None:
        """Why this fit has no Wald bound on the cured share, or None."""
        return None

    def _check_cure_bound(self, method: str) -> None:
        """Refuse the Wald bound where it means nothing."""
        from .._bootstrap import bound_method

        if bound_method(self, "cure_probability_cb", method, True) != "wald":
            return
        restored = getattr(self, "_restored", False)
        why = self._wald_cure_problem()
        if why is not None:
            raise ValueError(
                f"No Wald bounds for this {self.distribution.name} fit: "
                f"{why}, so its standard errors mean nothing. "
                + (
                    "Refit the model to its data for the likelihood-ratio "
                    "(method='lr') or bootstrap bounds, which a model "
                    "restored from a dict cannot compute."
                    if restored
                    else "Use method='lr' (the likelihood-ratio bounds, which "
                    "follow the likelihood to the limit) or "
                    "method='bootstrap'."
                )
            )
        self._warn_failures_still_arriving()

    def _warn_failures_still_arriving(self) -> None:
        """Warn that a Wald bound on the share is too narrow where failures
        were still arriving when the study ended: more than ``_LATE`` of them
        in the last fifth of it."""
        data = getattr(self, "data", None)
        if data is None:
            return
        c = np.asarray(data.c)
        if np.any((c != 0) & (c != 1)) or np.any(data.truncated_mask):
            return
        x, n = np.asarray(data.x, float), np.asarray(data.n, float)
        end, failed = float(x.max()), c == 0
        if not end > 0 or not failed.any():
            return
        late = float(n[failed & (x > 0.8 * end)].sum() / n[failed].sum())
        if late <= _LATE:
            return
        warnings.warn(
            f"Failures were still arriving when the study ended: {late:.0%} "
            f"of them came in its last fifth (after {0.8 * end:.4g} of "
            f"{end:.4g}). The share that never fails is then read from the "
            "shape of the fitted distribution past the last unit seen, and a "
            "Wald bound on it is too narrow. Use method='lr', which held its "
            "level on such studies, or follow the units for longer.",
            UserWarning,
            stacklevel=caller_stacklevel(),
        )

    @wald_needs_a_maximum
    def cure_probability_cb(
        self,
        Z: npt.ArrayLike | pd.DataFrame,
        alpha_ci: float = 0.05,
        bound: str = "two-sided",
        method: str = "wald",
        n_boot: int = 1000,
        random_state: Any = None,
    ) -> npt.NDArray:
        """
        Confidence bounds on :meth:`cure_probability`, the probability that
        a unit with covariates ``Z`` never fails.

        The result has a row per row of ``Z``: ``[lower, upper]`` for a
        two-sided bound, one number for ``bound="lower"`` or ``"upper"``.
        The cured share falls as the parameter it is read from rises
        (``lfp_p``, the share that can fail, in a mixture-cure model;
        ``theta``, the ceiling of the cumulative hazard, in a promotion-time
        one), so its lower bound is that parameter's upper bound at the row
        taken through ``1 - lfp_p`` or ``exp(-theta)``, and the other way
        round. The bounds stay between 0 and 1.

        They say how well the data settle the share *in this model*. Where
        the follow-up is too short to show the survival levelling off, the
        share is read from the shape of the fitted distribution past the
        last failure (:meth:`follow_up`), and the Wald bound is too
        narrow. On 300 units followed to the median of :math:`F_0`, nominal
        95% Wald bounds held a share of 0.3 in 37% of mixture-cure fits (43%
        had none) and 81% of promotion-time ones, against 97% and 96% for
        ``method="lr"``; followed past every life, both kinds held it in 95%.
        A Wald bound warns where failures were still arriving when the study
        ended, but not every such study shows it: prefer ``method="lr"``
        unless the units were followed well past the last failures.

        Parameters
        ----------
        Z : array_like or DataFrame
            The covariate rows, as for :meth:`cure_probability`.
        alpha_ci : float, optional
            One minus the confidence level. Default 0.05.
        bound : {'two-sided', 'lower', 'upper'}, optional
            The bound wanted, of the cured share.
        method : {'wald', 'lr', 'bootstrap', 'bca'}, optional
            As for :meth:`param_cb` with ``Z``: from the observed
            information (the default), the likelihood-ratio region, or
            ``n_boot`` refits to resampled units.
        n_boot : int, optional
            The number of refits of a bootstrap bound.
        random_state : int or numpy Generator, optional
            Seeds the resampling of a bootstrap bound.

        Examples
        --------
        >>> import numpy as np
        >>> from surpyval import WeibullMixtureCure
        >>> rng = np.random.default_rng(5)
        >>> lot = rng.binomial(1, 0.5, 600)
        >>> fails = rng.random(600) < np.where(lot == 1, 0.5, 0.2)
        >>> life = 100 * rng.weibull(2.0, 600)
        >>> x = np.where(fails & (life < 400), life, 400.0)
        >>> c = np.where(fails & (life < 400), 0, 1)
        >>> model = WeibullMixtureCure.fit(x, lot, c=c)
        >>> model.cure_probability([[0], [1]]).round(2)
        array([0.78, 0.47])
        >>> model.cure_probability_cb([[0], [1]]).round(2)
        array([[0.73, 0.82],
               [0.41, 0.53]])
        """
        from surpyval._likelihood_ratio.check import warn_read_from

        check_alpha_ci(alpha_ci)
        check_option("bound", bound, BOUNDS)
        self._check_cure_bound(method)
        warn_past_tested(alpha_ci, method)
        name = self._cure_parameter
        lost: list = []
        eta = np.asarray(
            self._parameter_at_rows_cb(
                name,
                Z,
                alpha_ci,
                _OTHER_SIDE[bound],
                method,
                n_boot,
                random_state,
                lost,
                linked=True,
                caller="cure_probability_cb",
            ),
            dtype=float,
        )
        for at, found in lost:
            warn_read_from(
                f"on cure_probability at rows {list(at)}",
                f"the likelihood-ratio bound on {name} at the same "
                f"covariate rows (the cured share is {self._cure_words})",
                found,
                alpha_ci,
                bound,
            )
        with np.errstate(over="ignore", under="ignore"):
            out = np.asarray(self._cured_from_link(eta), dtype=float)
        return out[:, ::-1] if bound == "two-sided" else out
