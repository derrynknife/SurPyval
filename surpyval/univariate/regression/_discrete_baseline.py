"""The refusal of a discrete baseline by the regressions that take one.

Their likelihood is a continuous life's: a failure at ``x`` counts as the
density ``h(x | Z) exp(-H(x | Z))``. The probability of a discrete life of
``k`` is ``S(k - 1 | Z) - S(k | Z)``, so a fit on a discrete baseline
maximised the wrong likelihood, in silence (#2236). A family that fits one
sets ``RegressionFitter._takes_discrete_baseline``, as proportional hazards
and proportional odds do (``_count_life.py``).
"""

from __future__ import annotations

from typing import Any

#: The continuous distribution whose survival a discrete one has at the
#: counts. (A ``Discretize`` holds its own.)
_CONTINUOUS = {"DiscreteWeibull": "Weibull", "Geometric": "Exponential"}


def refuse_discrete_baseline(
    distribution: Any, kind: str, factory: str, intervals: bool = True
) -> None:
    """Refuse a discrete ``distribution`` as the baseline of a ``kind`` of
    regression (``"proportional hazards"``), made by ``factory`` (``"PH"``).
    ``intervals`` says whether it fits interval-censored rows, which give the
    same model on a continuous baseline."""
    if not getattr(distribution, "discrete", False):
        return
    name = distribution.name
    twin = _CONTINUOUS.get(
        name, getattr(getattr(distribution, "dist", None), "name", None)
    )
    text = (
        f"The {kind} regressions take a continuous baseline, and {name} is "
        "discrete: the likelihood they fit is that of a continuous life, not "
        "of a count. (One saved by SurPyval 0.34 or before has wrong "
        "estimates.) For lives in whole periods use DiscreteTimeRegression"
    )
    # (the support is open at its lower end: Poisson's is (-1, inf))
    from_0 = (
        f" Both count from 1, and {name} from 0: add 1 to each count."
        if distribution.support[0] < 0
        else ""
    )
    if not intervals:
        raise ValueError(
            f"{text}, which has no frailty: give it the groups as "
            "covariates; or, where a period is short beside a life, "
            f"{factory}({twin or 'Weibull'}) on the counts as exact times."
            f"{from_0}"
        )
    raise ValueError(
        f"{text}, or "
        + (
            f"{factory}({twin}), for the same model,"
            if twin is not None
            else f"a continuous baseline, such as {factory}(Weibull),"
        )
        + " with each failure at count k given as the interval from k - 1 "
        f"to k: x=[k - 1, k] and c=2.{from_0}"
    )
