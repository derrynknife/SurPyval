# Calibration studies

Each study here simulates data sets from a model whose truth is known,
applies a method to each and compares a Monte Carlo summary (a coverage,
a test's size or power, a standardised bias) with what the method
promises. The rules are in `_montecarlo.py`; the jobs that run them are
in `.github/calibration_plan.py`. The coverage count itself (a `nan`
bound is a miss) is the package's, `surpyval/utils/_coverage.py`, which
the coverage check a user runs on a fitted model
(`Parametric.coverage_check`) uses too: one engine. Since the
maintainer's decision of 18 December 2026 the studies are a
representative set, which check the package's methods (and so the tool
a user checks their own bound with) and catch regressions; a user's
own model, bound and design is theirs to check.

**Calibration reports; it does not gate releases** (the maintainer's
decision of 15 December 2026; `DECISIONS.md`).

## The full studies: weekly, on `main`

`.github/workflows/calibration-weekly.yml` runs every study at its full
size every Saturday at 14:00 UTC (and by hand from the Actions tab),
about 70 runner-hours, in the plan's `studies` groups (`all` but the
weekly-only groups, whose correctness tests run on `dev` so that they
run before a release). Each job's summary
lists every check's line and the pooled coverage; the logs are kept for
90 days. A red weekly job is a finding: report it with its numbers and
investigate it on `dev`. It blocks no release. Coverage is documented
per method from the latest full results. The studies run on `main`, the
released code (the maintainer's decision of 18 December 2026), so a
change on `dev` is measured weekly only once it is released: run the
studies it touches in full locally.

A few calibration-marked tests that are not studies run in the weekly
run only (the plan's `WEEKLY_ONLY`, each with its reason): they take
longer than a release job allows, and a smoke run cannot shorten them.

Locally: `python -m pytest --run-calibration -rP <study file>`;
`python .github/calibration_plan.py since BASE HEAD` lists the studies a
change touches.

## The smoke run: every release pull request

The release run (`actions.yml`) runs every study as a smoke run, switched
on by `SURPYVAL_CALIBRATION_SMOKE=1` (`--calibration-smoke` sets it). It
is the same study, code and seeds at a few replicates: 20, or the
study's own `smoke=` count where one replicate takes minutes, so the
smoke replicates are the first of the full study's. It shows that every
study runs and that nothing is grossly wrong: an implementation bug,
never a statistical shortfall. In a smoke run

- a rate or a coverage fails only if it is further from its target than
  **max(0.15, 5 Monte Carlo standard errors) plus the study's slack**. At
  20 replicates a nominal 95% coverage fails at 0.65 or below, a 90% one
  at 0.55 or below, and a 5% test's size at 0.30 or above. A correct
  method fails one check with a probability of about 3e-5 (5e-4 at four
  replicates); a 95% band that is really a 50% band, or a test that
  rejects most of the time, fails;
- a standardised bias fails only beyond **max(1, t / sqrt(reps)) plus
  slack**, t the Student-t quantile of reps - 1 degrees of freedom at a
  two-sided 1e-4 (1.3 standard deviations at 20 replicates);
- the reported standard errors fail only if their ratio to the
  estimates' spread is outside the spread's own chi-square band at 1e-4,
  and at least **0.5 to 2**, plus the study's `se_slack`: a standard
  error that is a variance, or off by sqrt(n), fails. As in the full
  run, the ratio's rms and sd are taken over the same replicates, those
  with a finite standard error (`se_over_sd`), and the others are
  counted;
- a mean curve (or any mean of the replicates against its truth) fails
  only beyond **max(5, t) standard errors plus slack** (t as above: 4.9
  at 20 replicates, 14 at four; `smoke_mean_tolerance`);
- a variance estimated from the replicates, as a ratio to the variance
  the method gives, fails only outside its own chi-square band at
  1e-4, and at least **0.25 to 4** (`check_variance_ratio`);
- at least half the fits must give an estimate;
- a study's own assertions keep their full-run form, with a smoke check
  (usually the same rule on a rate) in front of them;
- a strict xfail (a known shortfall) is not strict;
- a study that raises fails.

Every smoke tolerance is at least the full rule's at the same replicate
count. Each line a check prints in a smoke run starts with `SMOKE`, and
the run ends with the rule: **a smoke report is not a coverage
result.** The pooled coverage is not kept in a smoke run.

Without the switch every study runs exactly as written.

**At four to eight replicates a smoke run checks little more than that
the study runs and returns finite results**: its bands are then wide
enough that only a result wrong by a large factor fails. The studies
whose replicates take minutes run that few (`smoke=` in the file):

| Study | Smoke replicates |
|---|---|
| `test_coverage_bootstrap` (the bootstrap and BCa designs) | 4 |
| `test_coverage_extra_parameters` (bootstrap 8, BCa 4) | 4 and 8 |
| `test_coverage_joint_frailty` (the main design and the first size study 4, the second 8) | 4 and 8 |
| `test_coverage_joint_marker_causes` | 4 |
| `test_coverage_multistate_panel_cycles`, `..._cycles_identified` | 4 |
| `test_coverage_nonparametric` (the Nair one-sided band) | 4 |
| `test_coverage_new_families` (the GeneralizedF's likelihood-ratio bounds) | 4 |
| `test_coverage_cox_npmle` | 8 |
| `test_coverage_copula` (the case bootstrap) | 8 |
| `test_change_point_size` | 8 |
| `test_coverage_multistate_cox_reset`, `..._panel_parametric`, `..._panel_regression` | 8 |
| `test_coverage_plain_families`, `test_coverage_gamma_lognormal` (bootstrap and BCa) | 8 |
| `test_coverage_cox_coefficients`, `..._curve_quantiles`, `..._degradation_life`, `..._first_failure`, `..._frailty_curves`, `..._next_failure_bounds` (the bootstraps, and the joint model's and the regression's likelihood-ratio bounds) | 8 |
| `test_coverage_multistate_parameters` (visits and the bootstrap) | 8 |
| `test_coverage_resampled_curves` (the case bootstrap 8, the cluster bootstrap 4) | 4 and 8 |
| `test_coverage_life_summaries` (the bootstrap) | 4 |
| `test_sbc_renewal_bayes` | 8 |
| `test_sbc_process_bayes_gauge` | 12 |

`git grep "smoke=" surpyval/tests/calibration` lists them as they are.

## Local runs

`SURPYVAL_CALIBRATION_WORKERS=N` caps the processes of every study's
own pool (`process_pool`); unset, each study keeps its own count (most
take every core, up to four or eight). Set it to share a machine, or to
`4` to run as a four-core GitHub runner does. `SURPYVAL_CALIBRATION_POOL`,
set by the plan for a few memory-heavy studies, still sets theirs.
Either way the results are the same: every replicate has its own seed.

## Writing or changing a study

- Fix the design, seeds and rules before the first run, and say them in
  the docstring. Never change a seed, a tolerance or a sample size to
  make a study pass; report a shortfall with its numbers.
- Declare the code it checks in `MODULES`, and the bounds whose coverage
  it checks in `COVERS` (`_covers.py`), as the conformance registry names
  them; or, with `no_registered_bound`, why there are none. Then rebuild
  the coverage map (docs/Contributing.rst, "The coverage map").
- Pass every replicate count through `smoke_reps(full)` (with
  `smoke=` where one replicate takes minutes, so the smoke run is a few
  minutes on a four-core runner), and give each of its own assertions a
  smoke check (`if smoke_run(): ...`).
  `surpyval/tests/test_calibration_smoke.py` checks both.
- Run it as a smoke run before pushing:
  `python -m pytest --run-calibration --calibration-smoke -rP -n 2 <file>`.
