"""Credible intervals of functions, checked beside the parameters.

With the true parameters drawn from the prior, a 90% credible interval of
any function of them holds its true value 90% of the time. The Bayesian
studies that check the parameters' intervals keep, from the same fits, the
intervals people read off them (``cri``, ``quantile_cri``, ``mean_cri``,
``mtbf_cri``), and a second test of the same file checks those, with the
rules here:

- the first 300 replicates of the study, its priors, designs and seeds;
- the regressions' survival, failure probability, cumulative hazard and
  density at one time, and one quantile (0.1; 0.4 for the zero-inflated
  one, whose 10% point is usually 0), at covariate 0.5 (1 for the cure
  model); each other study says what it asks for;
- the true values from the model's definition (``_functions.Truth``), not
  from the package;
- ``check_coverage``: within three Monte Carlo standard errors plus 0.01
  of 0.90 (0.90 +- 0.062), a nan bound a miss; a fit that refuses its data
  is left out, and is the first test's to count.

The quantities, times, replicates and the rule were fixed before any run
of these intervals; the parameters' results on the same fits were known.
The intervals use no random numbers of the study's own.
"""

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.special import expit, logit

from surpyval.tests.calibration._functions import Truth, check_lines
from surpyval.tests.calibration._montecarlo import smoke_reps

REPS = smoke_reps(300)
LEVEL = 0.90
ALPHA = 0.10
UPPER = 1e6
ON = ("sf", "ff", "Hf", "df")
#: ``COVERS`` names of ``ON``
CURVES = ("cri:sf", "cri:ff", "cri:Hf", "cri:df")

#: ``{label: (true value, model -> its interval)}``
Answers = dict[str, tuple[float, Callable[[Any], Any]]]


def curve(on: str, t: float, *z: Any) -> Callable[[Any], Any]:
    return lambda m: m.cri(t, *z, on=on, alpha_ci=ALPHA)


def life_answers(H: Callable[[float], float], t: float, *z: Any) -> Answers:
    """The four functions of a life with cumulative hazard ``H``."""
    life = Truth(H, UPPER)
    return {on: (getattr(life, on)(t), curve(on, t, *z)) for on in ON}


def regression_answers(name: str, theta: Any) -> Answers:
    """What is asked of regression ``name`` fitted to data from ``theta``
    (in the order of its parameters)."""
    t, z = (10.0, 1.0) if name == "WeibullMixtureCure" else (80.0, 0.5)
    p = 0.4 if name == "WeibullZeroInflated" else 0.1
    H = cumulative_hazard(name, theta, z)
    out = life_answers(H, t, [[z]])
    out[f"quantile {p}"] = (
        Truth(H, UPPER).qf(p),
        lambda m: m.quantile_cri(p, [[z]], alpha_ci=ALPHA),
    )
    return out


def cumulative_hazard(
    name: str, theta: Any, z: float
) -> Callable[[float], float]:
    """``H(t | z)`` of each regression: its definition."""
    if name == "ExponentialAH":
        rate, coef = theta
        return lambda t: (rate + coef * z) * t
    a, b, *more = theta
    if name == "WeibullPH":
        return lambda t: (t / a) ** b * np.exp(more[0] * z)
    if name == "WeibullPO":
        phi = np.exp(more[0] * z)  # the survival odds' multiplier

        def odds(t):
            h = (t / a) ** b
            return h + np.log(np.exp(-h) - np.expm1(-h) / phi)

        return odds
    if name == "WeibullDistributional":
        scale, shape = a * np.exp(-more[0] * z), b * np.exp(more[1] * z)
        return lambda t: (t / scale) ** shape
    if name == "WeibullZeroInflated":
        f0, a_coef, f_coef = more
        dead = expit(logit(f0) + f_coef * z)
        scale = a * np.exp(-a_coef * z)
        return lambda t: (t / scale) ** b - np.log1p(-dead)
    if name == "WeibullPromotionTimeCure":
        ceiling = more[0] * np.exp(more[1] * z)
        return lambda t: -ceiling * np.expm1(-((t / a) ** b))
    if name == "WeibullFrailty":
        coef, variance = more  # the frailty averaged over
        return lambda t: (
            np.log1p(variance * (t / a) ** b * np.exp(coef * z)) / variance
        )
    assert name == "WeibullMixtureCure"
    p, a_coef, p_coef = more
    fails = expit(logit(p) + p_coef * z)
    scale = a * np.exp(-a_coef * z)
    return lambda t: -np.log1p(fails * np.expm1(-((t / scale) ** b)))


def intervals(model: Any, answers: Answers) -> dict[str, tuple]:
    """``{label: (true value, lower, upper)}`` of one fit."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            label: (value, *np.ravel(interval(model)))
            for label, (value, interval) in answers.items()
        }


class Beside:
    """Keeps the intervals of the fits of a ``kit.sbc`` run: ``truth`` and
    ``fit`` stand in for the study's own and give the same results.
    ``answers(truth)`` is what is asked of a fit."""

    def __init__(self, truth: Any, fit: Any, answers: Any) -> None:
        self._truth, self._fit, self._answers = truth, fit, answers
        self.rows: list[dict[str, tuple]] = []
        self._now: Any = None

    def truth(self, rng: Any) -> Any:
        self._now = self._truth(rng)
        return self._now

    def fit(self, data: Any) -> Any:
        model = self._fit(data)
        if len(self.rows) < REPS:
            try:
                self.rows.append(intervals(model, self._answers(self._now)))
            except ValueError as error:  # (kit.sbc reads one as a refusal)
                raise RuntimeError(f"an interval refused: {error}") from error
        return model


def check_functions(
    name: str,
    rows: list[dict[str, tuple]],
    recorded: dict[str, tuple[float, str]] | None = None,
) -> None:
    """The rule on the intervals kept from a study's fits."""
    print(f"{name}: the intervals of {len(rows)} fits")
    labels = list(rows[0])
    check_lines(
        [[row[k] for k in labels] for row in rows],
        [f"{name} {k}" for k in labels],
        LEVEL,
        recorded,
    )
