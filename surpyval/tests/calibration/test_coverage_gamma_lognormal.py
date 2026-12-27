"""Coverage of the Gamma's and LogNormal's bounds that
``test_coverage_plain_families`` left out for their cost: the bootstrap
on every kind of data, the likelihood ratio on interval-censored and
left-truncated data, and the likelihood-ratio ``rmst_cb`` and
``mrl_cb``.

The design is ``test_coverage_plain_families``' own, through its
functions: the same truths (Gamma ``alpha`` 3, ``beta`` 0.3; LogNormal
``mu`` 2, ``sigma`` 0.5), n = 100, the same four kinds of data, the
same targets and their truths, 300 replicates, ``n_boot`` = 200, the
same counting of a bound that is ``nan`` or raised, and the same
tolerance (three Monte Carlo standard errors and a slack of 0.01: +/-
0.0477 at 95% and +/- 0.0620 at 90%, so a cell fails half the time when
it is 4.8 points off at 95%). Fixed, with the seeds, on 6 December
2026, before the first full run (``DECISIONS.md``); only the time of
two replicates a study at other seeds (900001 and 900002) was read
beforehand.

The studies (``STUDIES``, 14) and what each detects
---------------------------------------------------
*Bootstrap* (percentile intervals of 200 refits, at 90% and 95% from
the same refits; the case bootstrap since 10 December 2026, #1630, the
parametric bootstrap before), on complete, right-censored and
left-truncated data (interval-censored data, which the parametric
bootstrap refused, are not in the design): every bound the
bootstrap offers (``param_cb``;
``cb`` on ``sf``, ``ff``, ``Hf``, ``hf`` and ``df`` at the true 10%,
50% and 90% quantiles; ``quantile_cb`` at 10% and 50%; ``rmst_cb``;
``mrl_cb``; ``mean_cb`` and ``cs_cb`` have none). They detect a
resampling scheme that loses a kind of observation (a refit that drops
the censoring, the intervals or the entry times narrows or shifts every
interval), and the percentile interval's own bias at n = 100. For the
LogNormal on right-censored data ``test_coverage_bootstrap`` already
checks the parameters, ``sf`` and the quantiles at 100 units, so that
study has the other 14 targets alone (``ELSEWHERE``).

*Likelihood ratio on interval-censored and left-truncated data*: every
bound (``param_cb``, the 15 ``cb`` cells, ``quantile_cb``, ``mean_cb``,
``cs_cb``, ``rmst_cb``, ``mrl_cb``). They detect a profile likelihood
that is not the fit's on such data (a search that leaves out the
truncation or the intervals' terms), and a critical value or search
that stops short.

*Likelihood-ratio* ``rmst_cb`` *and* ``mrl_cb`` *on complete and
right-censored data*, alone (the other bounds of those studies are in
``test_coverage_plain_families``): they detect a search over a
function that is a numerical integral stopping short of the level.

*Seeds.* A study's replicates are the children of
``numpy.random.SeedSequence([SEED, family, data, method])``, with this
module's ``SEED`` and the positions in ``test_coverage_plain_families``'
``FAMILIES``, ``DATA`` and ``METHODS``.

*Cost.* A replicate on one core took (seconds, the two timed): the
bootstrap 18 (Gamma, complete), 21 (right) and 29 (truncated), and 7,
13 and 21 for the LogNormal; the likelihood-ratio ``rmst_cb`` and
``mrl_cb`` together 11 (Gamma) and 5 (LogNormal), and the other 23
likelihood-ratio bounds 6 (Gamma) and 2 to 5 (LogNormal) on interval
and truncated data. On three cores that is about 30, 35 and 50 minutes
for the Gamma's bootstrap studies and three hours for the six, and two
and a quarter hours for the eight likelihood-ratio studies.

Results (the first full run, 6 December 2026, these seeds)
----------------------------------------------------------
14 studies and 338 cells, every one inside its tolerance; no fit
raised and no bound was ``nan``. Nothing is in ``SHORTFALL``.

- Likelihood ratio (8 studies, 100 cells at 95%): 0.903 to 0.973, mean
  0.946. On interval-censored data the 23 bounds covered 0.937 to
  0.953 (Gamma) and 0.937 to 0.957 (LogNormal); on left-truncated data
  0.933 to 0.973 and 0.927 to 0.957. ``rmst_cb`` and ``mrl_cb`` on
  complete and right-censored data covered 0.967, 0.967, 0.940 and
  0.903 (Gamma) and 0.927, 0.943, 0.950 and 0.937 (LogNormal). The
  lowest cell, the Gamma's ``mrl_cb`` on right-censored data (0.903,
  with 0.043 of the truths below the bound and 0.053 above), is 0.001
  inside the tolerance and 3.7 standard errors below the level: no
  failure by the rule fixed beforehand, and the cell to watch.
- Bootstrap (6 studies, 119 cells at each level): 0.857 to 0.940 at
  90% (mean 0.904) and 0.920 to 0.977 at 95% (mean 0.951). By study,
  at 95%: Gamma 0.923 to 0.957 (complete), 0.943 to 0.977 (right) and
  0.930 to 0.967 (truncated); LogNormal 0.947 to 0.973, 0.943 to 0.967
  and 0.920 to 0.957. The lowest cells are the density's and hazard's
  in a tail (``df`` at the 10% quantile on truncated data, 0.857 at
  90% for both families; the Gamma's ``hf`` at the 90% quantile on
  complete data, 0.857).

On three cores the eight likelihood-ratio studies took 165 minutes
(Gamma 19, 29, 40 and 28 for complete, right, interval and truncated;
LogNormal 8, 10, 13 and 18) and the six bootstrap studies 180 (Gamma
24, 36 and 55; LogNormal 12, 19 and 34): five and three quarter hours.
"""

import pytest

from surpyval.tests.calibration import test_coverage_plain_families as plain
from surpyval.tests.calibration._montecarlo import smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/_likelihood_ratio/",
    "surpyval/univariate/parametric/distributions/",
    "surpyval/univariate/parametric/discrete_fitter.py",
)

SEED = 20261206
NAMES = ("Gamma", "LogNormal")
#: The numerical summaries ``test_coverage_plain_families`` leaves out
#: of these families' likelihood-ratio studies.
SUMMARIES = ("rmst", "mrl")
#: What ``test_coverage_bootstrap`` checks for the LogNormal on
#: right-censored data at 100 units.
ELSEWHERE = ("param:", "sf@", "quantile@")


def _targets(name, data, method):
    """The bounds of this module's (name, data, method) study."""
    every = plain._targets(name, method)
    if method == "lr":
        if data in plain.FAMILIES[name].lr:
            return list(SUMMARIES)
        return every + list(SUMMARIES)
    if (name, data) == ("LogNormal", "right"):
        return [t for t in every if not t.startswith(ELSEWHERE)]
    return every


#: The bootstrap refuses left- and interval-censored data (a resample
#: would need the inspection times, which the data do not record).
NO_BOOTSTRAP = ("interval",)
STUDIES = [
    (name, data, method)
    for method in ("lr", "bootstrap")
    for name in NAMES
    for data in plain.DATA
    if not (method == "bootstrap" and data in NO_BOOTSTRAP)
]

#: The bounds this study covers (_covers.py), read from its own design.
COVERS = tuple(
    plain.study_covers(name, data, method, _targets(name, data, method))
    for name, data, method in STUDIES
)

# Known shortfalls, as ``test_coverage_plain_families.SHORTFALL``.
SHORTFALL: dict = {}


def _cases(method):
    return [
        pytest.param(
            name,
            data,
            id=f"{name}-{data}",
            marks=(
                [
                    pytest.mark.xfail(
                        strict=True,
                        raises=plain.KnownShortfall,
                        reason=SHORTFALL[(name, data, method)][0],
                    )
                ]
                if (name, data, method) in SHORTFALL
                else []
            ),
        )
        for name, data, study_method in STUDIES
        if study_method == method
    ]


def _check(name, data, method):
    # A bootstrap replicate takes most of a minute locally: eight in a
    # smoke run.
    smoke = 8 if method == "bootstrap" else 20
    cells, bad = plain._study(
        name,
        data,
        method,
        reps=smoke_reps(plain._reps(name, method), smoke=smoke),
        targets=_targets(name, data, method),
        seed=SEED,
        tag="-more",
    )
    plain._judge(cells, bad, SHORTFALL.get((name, data, method)))


@pytest.mark.parametrize("name, data", _cases("lr"))
def test_likelihood_ratio_coverage(name, data):
    _check(name, data, "lr")


@pytest.mark.parametrize("name, data", _cases("bootstrap"))
def test_bootstrap_coverage(name, data):
    _check(name, data, "bootstrap")
