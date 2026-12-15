# Calibration studies

Each study here simulates data sets from a model whose truth is known,
applies a method to each and compares a Monte Carlo summary (a coverage,
a test's size or power, a standardised bias) with what the method
promises. The rules are in `_montecarlo.py`; the jobs that run them are
in `.github/calibration_plan.py`.

**Calibration reports; it does not gate releases** (the maintainer's
decision of 15 December 2026; `DECISIONS.md`).

## The full studies: weekly, on `dev`

`.github/workflows/calibration-weekly.yml` runs every study at its full
size every Saturday at 14:00 UTC (and by hand from the Actions tab),
about 20 runner-hours, in the plan's `all` groups. Each job's summary
lists every check's line and the pooled coverage; the logs are kept for
90 days. A red weekly job is a finding: report it with its numbers and
investigate it on `dev`. It blocks no release. Coverage is documented
per method from the latest full results.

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
  error that is a variance, or off by sqrt(n), fails;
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

## Writing or changing a study

- Fix the design, seeds and rules before the first run, and say them in
  the docstring. Never change a seed, a tolerance or a sample size to
  make a study pass; report a shortfall with its numbers.
- Declare the code it checks in `MODULES`.
- Pass every replicate count through `smoke_reps(full)` (with
  `smoke=` where one replicate takes minutes, so the smoke run is a few
  minutes on a four-core runner), and give each of its own assertions a
  smoke check (`if smoke_run(): ...`).
  `surpyval/tests/test_calibration_smoke.py` checks both.
- Run it as a smoke run before pushing:
  `python -m pytest --run-calibration --calibration-smoke -rP -n 2 <file>`.
