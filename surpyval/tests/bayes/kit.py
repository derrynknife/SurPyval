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
    also: Any = None,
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
    also : callable, optional
        ``also(model, truth, data)``, called with every fit made: for a
        study that counts more than the parameters.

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
        if also is not None:
            also(model, truth, data)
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
#: two units, for the families whose draws are always reweighted: 1e-5,
#: as everything else compared. Restored 9 Dec 2026 (the maintainer's
#: decision, DECISIONS.md). The history: 1e-5 was the rule written before
#: the first run; on 7 Dec 2026 it was restated as 1e-4 after one end (a
#: weighted quantile of the draws, whose smoothed weights are set by
#: rank) was 3.85e-5 off, and that restatement is withdrawn. That end, of
#: the Royston-Parmar regression on the hazard scale, is compared to the
#: resolution of a weighted quantile instead (``same_weighted_quantile``;
#: the maintainer's decision of 16 Dec 2026).
ENDS = 1e-5


def same_reweighting(got: Any, ref: Any) -> None:
    """The reweighting itself is the same in both fits: the same number
    of draws outside the model (where the family counts them), the same
    weights once sorted (two nearly tied draws may have swapped theirs),
    each to 1e-5 of itself or of the mean weight, whichever is larger
    (``|a - b| <= 1e-5 * max(|b|, mean weight)``), and the same Pareto k
    to 1e-5.

    The weight rule is the maintainer's decision of 16 Dec 2026
    (``DECISIONS.md``), replacing "each to 1e-5 of itself" (9 Dec 2026),
    which failed on one weight of 1,022 of the univariate Royston-Parmar
    fit, the smallest (about 4e-9, a draw with 4e-6 of the mean weight):
    3.980327e-09 on arm64 and 3.980527e-09 on Linux 3.13 against
    3.980694e-09 on the failing run, 4e-5 of itself either way, on one
    side or the other depending on platform and library build. Every
    other weight agrees to 2e-6 of itself or better and Pareto k to
    3e-6. A relative error on a weight that counts for nothing measures
    rounding, not the reweighting; held to the mean weight, the
    smallest weights are compared at the scale where they would matter.
    The history: on 7 Dec 2026 the coordinating session restated the
    measure after results (1e-5 of the mean weight alone, then the total
    variation of the sorted weights to 1e-6); those were withdrawn on 9
    Dec 2026."""
    assert got.diagnostics.get("outside_model") == ref.diagnostics.get(
        "outside_model"
    )
    a = np.sort(got.posterior.weights)
    b = np.sort(ref.posterior.weights)
    assert a.shape == b.shape
    allowed = 1e-5 * np.maximum(np.abs(b), b.mean())
    off = np.abs(a - b)
    worst = int(np.argmax(off / allowed))
    assert np.all(off <= allowed), (
        f"{int(np.sum(off > allowed))} of {b.size} sorted weights differ "
        f"by more than 1e-5 of themselves or of the mean weight; the "
        f"worst {a[worst]:.6e} against {b[worst]:.6e} (mean {b.mean():.6e})"
    )
    assert (
        abs(
            float(got.diagnostics["pareto_k"])
            - float(ref.diagnostics["pareto_k"])
        )
        <= 1e-5
    )


def same_weighted_quantile(
    got: tuple[Any, Any],
    ref: tuple[Any, Any],
    have: float,
    want: float,
    level: float,
) -> None:
    """Two fits' weighted quantiles at ``level`` (``have`` of ``got``,
    ``want`` of ``ref``; ``got`` and ``ref`` are each ``(values,
    weights)`` of the draws, the weights summing to 1) are the same to
    the resolution of a weighted quantile: each end lies, in the other
    fit's weighted distribution of the draws, within the weight of one
    draw at ``level``.

    A weighted quantile (``weighted_quantile``: linear between the sorted
    values at their mid-weights) cannot resolve its level more finely
    than the mass of the draws it falls between; and the comparison is
    made in that probability, not in the value, so it does not depend on
    which of two nearly tied draws ranks first (a swap of two weights
    moves the level by their difference, a small share of either)."""
    from surpyval.bayes.engines.grid import weighted_quantile

    def position(values: Any, weights: Any, v: float) -> tuple:
        values = np.asarray(values, dtype=float)
        weights = np.asarray(weights, dtype=float)
        order = np.argsort(values, kind="stable")
        vs, ws = values[order], weights[order]
        mid = np.cumsum(ws) - 0.5 * ws
        j = int(np.clip(np.searchsorted(mid, level), 1, len(mid) - 1))
        return float(np.interp(v, vs, mid)), float(max(ws[j - 1], ws[j]))

    # (each end is its own fit's weighted quantile, so this reads them
    # as the fits computed them)
    for (values, weights), end in ((got, have), (ref, want)):
        assert np.isclose(
            weighted_quantile(values, weights, level), end, rtol=1e-12, atol=0
        )
    at_got, mass_got = position(*got, want)
    at_ref, mass_ref = position(*ref, have)
    mass = max(mass_got, mass_ref)
    assert abs(at_got - level) <= mass and abs(at_ref - level) <= mass, (
        f"the ends {have!r} and {want!r} are at the levels {at_got:.6g} "
        f"and {at_ref:.6g} of each other's draws, not within one draw's "
        f"weight ({mass:.3g}) of {level:g}"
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
            said, reasons = [], []
            for k in self.seen:
                said.append(f"{k}: {self.seen[k]}")
                if self.recorded[k] not in reasons:
                    reasons.append(self.recorded[k])
            pytest.xfail(
                "Measured: " + "; ".join(said) + ". " + " ".join(reasons)
            )
