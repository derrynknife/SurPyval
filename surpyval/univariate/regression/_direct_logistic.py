"""The maximum-likelihood fit of a regression whose log odds of failure are
linear, solved by Newton's steps and not searched for: the proportional odds
of a LogLogistic and of a Logistic, and the accelerated failure time of a
LogLogistic.

The log odds of a unit are ``b y + a + g'Z``, ``y`` the age or its log. Which
``b``, ``a`` and ``g`` are the best is worked out by
``parametric.fitters.direct_logistic``, and what it proves of them is Theorem
4 of ``docs/proofs/logistic_solved``. Here the data are brought to what it
takes, and its answer to the parameters of the regression. Where there is
none the fit is searched for as any other.
"""

from typing import Any

import numpy as np

from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.parametric.fitters.direct_logistic import best_line
from surpyval.univariate.regression.kinds import (
    ACCELERATED_FAILURE_TIME,
    PROPORTIONAL_ODDS,
)
from surpyval.utils.newton_down import Down

from ._scaled_design import Solved, design_of, in_parameters

#: The regressions with linear log odds, and whether in the log of the age
_LINEAR = {
    (PROPORTIONAL_ODDS, "LogLogistic_"): True,
    (PROPORTIONAL_ODDS, "Logistic_"): False,
    (ACCELERATED_FAILURE_TIME, "LogLogistic_"): True,
}


def solve(
    kind: str, dist: Any, data: Any, kept: "list[int] | None" = None
) -> "Solved | None":
    """The best parameters of the regression of ``kind`` on ``dist``, a
    LogLogistic or a Logistic of the package's own, for ``data``, a
    ``SurpyvalData`` with its covariates; ``None`` for others, for data with a
    truncation, and where there is no best one or it was not shown to be. With
    ``kept`` the coefficients of the other covariates are held at 0.

    Examples
    --------
    >>> from surpyval import LogLogistic, SurpyvalData
    >>> from surpyval.univariate.regression._direct_logistic import solve
    >>> data = SurpyvalData([3, 4, 5, 6, 8, 9], c=[0, 0, 0, 0, 0, 1])
    >>> data.add_covariates([[0.0], [1], [0], [1], [0], [1]])
    >>> found = solve("Proportional Odds", LogLogistic, data)
    >>> found.params.round(3).tolist(), found.evaluations < 10
    ([4.951, 3.786, 0.919], True)
    """
    logged = _LINEAR.get((kind, family_of(dist)))
    if logged is None or data.x_tl.size or data.x_tr.size:
        return None
    with np.errstate(all="ignore"):
        design = design_of(data, kept, logged=logged, looks=True)
        if design is None:
            return None
        known, running, between, _ = design.sizes
        long = np.zeros(len(design.n))
        long[known + running : known + running + between] = design.gap
        line = best_line(
            design.A[:, 0],
            np.repeat([0, 1, 2, -1], design.sizes),
            design.n,
            long,
            design.A[:, 2:],
        )
        if line is None:
            return None
        found = Down(
            line.params,
            -line.log_likelihood,
            line.gap,
            line.looks,
            line.slope,
            line.information,
        )
        if kind == ACCELERATED_FAILURE_TIME:
            return in_parameters(design, found, accelerated=True)
        # (a covariate's effect multiplies the odds of having survived)
        return in_parameters(design, found, sign=-1)
