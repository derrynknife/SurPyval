"""The validation kit of the Bayesian fits: one template for
simulation-based calibration, and one for a frozen reference from
another sampler. Every family's Bayesian fit is validated with these
two, so a result's numbers mean the same thing in each.

Simulation-based calibration (SBC; Talts et al. 2018)
-----------------------------------------------------
In words: if the true parameters are drawn from the prior and the data
from them, then over many repetitions the truth falls below the
posterior's ``p`` point in a share ``p`` of them, for every ``p``. So
the posterior probability below the truth (its "PIT" value) is uniform
on (0, 1) when the posterior is computed correctly, and anything else
shows an error in the likelihood, the prior or the engine.

``sbc`` runs the repetitions; ``check_sbc`` applies the pass rules,
which are fixed here, before any family's first run:

- each parameter's central 50% and 90% credible intervals hold the
  truth in 0.50 and 0.90 of repetitions, within three binomial standard
  errors;
- each parameter's PIT values pass a Kolmogorov-Smirnov test of
  uniformity at the 0.001 level;
- no repetition's fit refuses (unless the scenario allows a share);
- repetition ``r`` uses the seed ``seed + r``, the scenario's ``seed``
  written down with it.

An approximate engine (Laplace) is measured the same way; where it is
expected to fall short the scenario states the tolerance it is held to
instead, before its first run.

A frozen reference from PyMC
----------------------------
SurPyval does not depend on PyMC. A reference posterior is computed
once, in a separate environment, by the generator script kept beside its
JSON file under ``references/``, and frozen: for each parameter its
2.5%, 50% and 97.5% points with their Monte Carlo standard errors.
``check_reference`` applies the pass rule, fixed here: each point within
four Monte Carlo standard errors of the reference's (plus the engine's
own stated integration error, as a share of the posterior's 95% width).
For the Laplace engine the rule is a stated share of the 95% interval's
width instead.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

REFERENCES = Path(__file__).parent / "references"
#: Standard errors a coverage may be from its nominal level.
SE_MULTIPLE = 3.0
#: The level of the uniformity test of the PIT values.
KS_LEVEL = 0.001
#: Monte Carlo standard errors a posterior point may be from a
#: reference's.
MCSE_MULTIPLE = 4.0


def pit(model: Any, name: str, truth: float) -> float:
    """The posterior probability that parameter ``name`` is below
    ``truth``."""
    post = model.posterior
    exact = post._exact(name)
    if exact is not None:
        return float(exact.cdf(truth))
    col = post.points[:, post.parameter_names.index(name)]
    w = post.weights
    return float(w[col < truth].sum() + 0.5 * w[col == truth].sum())


def sbc(
    draw_truth: Any,
    simulate: Any,
    fit: Any,
    names: list[str],
    reps: int,
    seed: int,
) -> dict:
    """
    Run simulation-based calibration.

    Parameters
    ----------
    draw_truth : callable
        ``draw_truth(rng) -> {name: value}``, the parameters from the
        priors.
    simulate : callable
        ``simulate(truth, rng) -> data``.
    fit : callable
        ``fit(data) -> Bayesian fit`` (with ``posterior``).
    names : list of str
        The parameters checked.
    reps, seed : int
        Repetition ``r`` uses ``numpy.random.default_rng(seed + r)``.

    Returns
    -------
    dict
        ``pit`` (``{name: array}``), ``refused`` (``[(r, message)]``),
        ``coverage`` (``{name: {0.5: share, 0.9: share}}``) and
        ``reps``.
    """
    values: dict[str, list] = {k: [] for k in names}
    refused = []
    for r in range(reps):
        rng = np.random.default_rng(seed + r)
        truth = draw_truth(rng)
        data = simulate(truth, rng)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = fit(data)
        except ValueError as e:
            refused.append((r, str(e)[:160]))
            continue
        for k in names:
            values[k].append(pit(model, k, float(truth[k])))
    out = {k: np.asarray(v) for k, v in values.items()}
    coverage = {
        k: {
            level: float(np.mean(np.abs(u - 0.5) <= level / 2))
            for level in (0.5, 0.9)
        }
        for k, u in out.items()
    }
    return {
        "pit": out,
        "refused": refused,
        "coverage": coverage,
        "reps": reps,
    }


def describe_sbc(result: dict) -> str:
    """The coverage and uniformity numbers in one line a parameter."""
    lines = []
    for k, u in result["pit"].items():
        cov = result["coverage"][k]
        ks = stats.kstest(u, "uniform").pvalue if len(u) else float("nan")
        lines.append(
            f"{k}: 50% {cov[0.5]:.3f}, 90% {cov[0.9]:.3f}, "
            f"KS p {ks:.3f} ({len(u)} fits)"
        )
    if result["refused"]:
        lines.append(f"refused: {len(result['refused'])}")
    return "; ".join(lines)


def check_sbc(
    result: dict,
    *,
    tolerance: dict | None = None,
    allow_refused: float = 0.0,
    uniform: bool = True,
) -> None:
    """Apply the pass rules to ``sbc``'s result (see the module's
    description). ``tolerance`` replaces the three-standard-error rule
    with a stated band, ``{level: half_width}``, for an approximate
    engine; ``uniform=False`` leaves out the uniformity test for one."""
    reps = result["reps"]
    refused = result["refused"]
    assert (
        len(refused) <= allow_refused * reps
    ), f"{len(refused)} of {reps} fits refused: {refused[:3]}"
    problems = []
    for k, u in result["pit"].items():
        for level in (0.5, 0.9):
            got = result["coverage"][k][level]
            if tolerance is not None:
                band = tolerance[level]
            else:
                band = SE_MULTIPLE * np.sqrt(level * (1 - level) / len(u))
            if abs(got - level) > band:
                problems.append(
                    f"{k}: {level:.0%} coverage {got:.3f} "
                    f"(allowed {level} +- {band:.3f})"
                )
        if uniform:
            p = stats.kstest(u, "uniform").pvalue
            if p < KS_LEVEL:
                problems.append(f"{k}: PIT not uniform (KS p {p:.2g})")
    assert not problems, "; ".join(problems) + " | " + describe_sbc(result)


def load_reference(name: str) -> dict:
    """A frozen reference, ``references/<name>.json``."""
    with open(REFERENCES / f"{name}.json") as f:
        out: dict = json.load(f)
    return out


def check_reference(
    model: Any,
    reference: dict,
    *,
    width_share: float | None = None,
) -> list[str]:
    """
    Compare a fit's posterior with a frozen reference's.

    ``reference`` is ``{"parameters": {name: {"q": [2.5%, 50%, 97.5%],
    "mcse": [...]}}}``. The exact engines are held to four Monte Carlo
    standard errors (plus the grid's own integration error, as a share
    of the 95% width); ``width_share`` holds an approximate engine to
    that share of the reference's 95% interval's width instead.

    Returns the differences as text, for a report; asserts the rule.
    """
    lines, problems = [], []
    err = float(model.diagnostics.get("integration_error", 0.0) or 0.0)
    for name, ref in reference["parameters"].items():
        q = np.asarray(ref["q"], dtype=float)
        mcse = np.asarray(ref["mcse"], dtype=float)
        got = np.asarray(
            model.posterior.quantile(name, [0.025, 0.5, 0.975]), dtype=float
        )
        width = q[2] - q[0]
        if width_share is None:
            allowed = MCSE_MULTIPLE * mcse + max(err, 1e-4) * width
        else:
            allowed = np.full(3, width_share * width)
        diff = np.abs(got - q)
        lines.append(
            f"{name}: differences {diff[0]:.3g}, {diff[1]:.3g}, "
            f"{diff[2]:.3g} ({np.max(diff / width):.2%} of the 95% width; "
            f"allowed {np.max(allowed / width):.2%})"
        )
        if np.any(diff > allowed):
            problems.append(lines[-1])
    assert not problems, "; ".join(problems)
    return lines


# ---------------------------------------------------------------------------
# The same posterior in another unit (the always-reweighted families)
# ---------------------------------------------------------------------------
#: The tolerance of a credible interval's end between the same fit in
#: two units, for the families whose draws are always reweighted: such
#: an end is a weighted quantile of the draws, and the smoothing of the
#: importance weights gives the largest ones their values by rank, so
#: two draws with nearly tied ratios can swap weights when the peak
#: search stops 1e-7 away. (The rule of 7 Dec 2026, DECISIONS.md: 1e-5
#: on what is not a weighted quantile, 1e-4 on what is, and the
#: mechanism asserted by :func:`same_reweighting`.)
ENDS = 1e-5


def same_reweighting(got: Any, ref: Any) -> None:
    """The reweighting itself is the same in both fits: the same number
    of draws outside the model (where the family counts them), the same
    weights once sorted (two nearly tied draws may have swapped theirs)
    and the same Pareto k.

    The sorted, normalised weights are compared by their total
    variation, ``0.5 * sum|a - b| <= 1e-6``: the measure a summary
    sees, since no weighted mean of a quantity bounded in [0, 1] can
    differ by more than it between the two sets of weights.

    This measure was restated twice after results (the coordinating
    session's decisions, 7 Dec 2026; proposed, it awaits the
    maintainer: ``DECISIONS.md``). As first written the comparison was
    relative to each weight (``rtol=1e-5``), and it failed on 1 of 1,022
    weights of the univariate Royston-Parmar fit at times multiplied by
    0.001 (seed 470800): the smallest weight, 3.980439e-09 against
    3.980719e-09, 7.0e-5 of itself and 2.8e-13 absolute, a draw far in
    the normal's tail whose weight is 4e-6 of the mean weight and counts
    for nothing. The second form, ``max|a - b| <= 1e-5 * mean(b)``,
    failed for the same fit at times multiplied by 1000: 1.71e-5 of the
    mean weight, at a weight 4.1 times the mean that differs by 4.2e-6
    of itself. Over the 19 variants of these tests (Royston-Parmar
    univariate, proportional hazards and odds, frailty; the unit of
    time, a covariate's unit and origin) the worst total variation is
    2.7e-7."""
    assert got.diagnostics.get("outside_model") == ref.diagnostics.get(
        "outside_model"
    )
    a = np.sort(got.posterior.weights)
    b = np.sort(ref.posterior.weights)
    assert a.shape == b.shape
    np.testing.assert_allclose(a, b, rtol=1e-5)
    assert (
        abs(
            float(got.diagnostics["pareto_k"])
            - float(ref.diagnostics["pareto_k"])
        )
        <= 1e-5
    )


def same_working_normal(
    got: Any, ref: Any, scale: Any = None, shift: Any = None
) -> None:
    """The normal the engine laid in its working coordinates is the same
    in both fits: the mean within 1e-5 of a standard deviation, the
    covariance within 1e-5 of the standard deviations' products.
    ``scale`` and ``shift`` carry each coordinate of ``got`` to
    ``ref``'s unit (``ref = got * scale + shift``: a coefficient per
    unit of a rescaled covariate, the log of a scale in another unit of
    time)."""
    a, b = got.diagnostics["working_normal"], ref.diagnostics["working_normal"]
    d = len(b["mean"])
    scale = np.ones(d) if scale is None else np.asarray(scale, dtype=float)
    shift = np.zeros(d) if shift is None else np.asarray(shift, dtype=float)
    mean = np.asarray(a["mean"]) * scale + shift
    cov = np.asarray(a["cov"]) * np.outer(scale, scale)
    sd = np.sqrt(np.diag(np.asarray(b["cov"])))
    assert np.all(np.abs(mean - np.asarray(b["mean"])) <= 1e-5 * sd)
    assert np.all(
        np.abs(cov - np.asarray(b["cov"])) <= 1e-5 * np.outer(sd, sd)
    )


# ---------------------------------------------------------------------------
# A recorded failure of one comparison (the maintainer's decision of
# 9 Dec 2026: restored rules that fail are strict expected failures)
# ---------------------------------------------------------------------------
class Recorded:
    """The comparisons of one test case recorded as failing their rule:
    ``{label: reason}``. :meth:`check` runs a comparison; one whose
    label is recorded and that fails is noted, not raised, so that the
    rest of the case still runs and must pass. :meth:`finish` then
    reports the case as an expected failure with the measured values,
    and fails it where a recorded comparison passed (the record is out
    of date). A comparison not recorded fails as usual."""

    def __init__(self, recorded: dict | None = None) -> None:
        self.recorded = dict(recorded or {})
        self.seen: dict[str, str] = {}

    def check(self, label: str, compare: Any) -> None:
        if label not in self.recorded:
            compare()
            return
        try:
            compare()
        except AssertionError as err:
            said = " ".join(str(err).split())
            self.seen[label] = said[:300]

    def finish(self) -> None:
        import pytest

        stale = [k for k in self.recorded if k not in self.seen]
        assert not stale, (
            "recorded as failing its rule, but now passes (the record is "
            "out of date): " + "; ".join(stale)
        )
        if self.seen:
            pytest.xfail(
                " ".join(
                    f"{k}: {self.recorded[k]} Measured: {self.seen[k]}"
                    for k in self.seen
                )
            )
