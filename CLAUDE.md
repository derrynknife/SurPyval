# CLAUDE.md

Pointers for an agent working in this repository. The documents below are
the sources of truth; read the one for your task rather than relying on
this summary, and fix them, not this file, when they are wrong.

- `docs/Contributing.rst`: setup, where a test goes, the conformance suite,
  scenario cards, refactor snapshots, mutation testing, branching, releases
  and the docs build.
- `docs/Conventions.rst`: the data model (`x`, `c`, `n`, `t`), censoring
  codes, missing values, units, seeds, serialisation.
- `docs/Design Principles.rst`: the numbered rules every model keeps and
  the tests that check each one. Review a change against it.
- `DECISIONS.md`: design decisions and who made them. Check the principles
  before asking the maintainer; record a decision you make here.
- `MODEL_ATLAS.md`: a map for placing a new model; not a plan.
- `.claude/skills/surpyval/SKILL.md`: how to *use* the package.

## Branches and releases

- Branch from `dev`; open pull requests into `dev`. Never into
  `main`.
- A release is one pull request `dev` -> `main`, **not a draft**, then
  the publish workflow run on `main`
  (`gh workflow run publish.yml --ref main -f version=X.Y`), which
  publishes, tags and creates the GitHub Release. Close the draft CI
  check of dev first (GitHub allows one open pull request `dev` ->
  `main`), and reopen it, still a draft, once the publish workflow has
  finished (it refuses a draft's run at the released commit): with no
  draft open, a push to `dev` runs nothing.
- CI (`actions.yml`) runs on a pull request from `dev` into `main`; a
  newer push to `dev` cancels its out-of-date run. Pull requests into
  `dev` get no checks. What runs (`DECISIONS.md`, 28 Dec 2026):
  - **push** (each push to `dev` while the *draft* pull request `dev` ->
    `main`, the CI check of dev, is open): a limited set. Lint; the tests
    recorded at under 2 seconds and the new ones (`--quicker-than=2`), on
    3.12 in four parts, and on 3.11 and 3.13 in one part each those of the
    conformance sample not marked slow and of the modules a version
    difference has broken before; doctests on 3.12, the quicker PyMC
    tests, torch, wheel, docs. No coverage, no calibration smoke run. A
    fault that only a slower test shows is not found by a push: run the
    slow tests of what you changed yourself, and read the nightly run.
  - **release** (the pull request is not a draft; when in doubt the
    workflow runs this): everything. 3.12 in full in twelve parts, 3.11
    and 3.13 in the larger sample, doctests on all three, all PyMC tests,
    the other jobs of push, and the calibration smoke run, started after
    the test parts finish.
  - **nightly** (11:47 UTC, `dev`): 3.12 in full, the larger 3.11 and
    3.13 sample, doctests on these two, all PyMC tests and the calibration
    smoke run. Where it does not pass, `failed-night.yml` opens an issue
    ("The nightly test run on dev failed"), or comments on the open one:
    mend the faults on `dev`, then close it. A schedule runs `main`'s copy of the workflow, so 3.12 in
    full starts only after the release of 0.37; until then only the
    release runs the slow tests on 3.12.
  - **weekly** (`calibration-weekly.yml`): the full studies on `main`,
    3.11 and 3.13 in full, the weekly-only tests and the likelihood-ratio
    bounds check on random data (`scripts/lr_bounds_check.py`) on `dev`.

  Locally, run the tests for what you changed (the
  touched modules' tests, their doctests, the matching `-k` conformance
  cases); run the full suite only when the maintainer asks (cap xdist at
  `-n 4` when you do). Read a red run, fix on `dev`, push again.
- Calibration reports; it does not gate releases (`DECISIONS.md`, 15 Dec
  2026). The release and nightly runs run every calibration study as a
  smoke run
  (`SURPYVAL_CALIBRATION_SMOKE=1`, `--calibration-smoke` locally): a few
  replicates each, failing only on a grossly wrong result
  (`surpyval/tests/calibration/README.md`). The full studies run weekly on
  `main` (`calibration-weekly.yml`; the released code, `DECISIONS.md`,
  18 Dec 2026) and report; a pull request into `dev` regenerates
  `docs/Coverage.rst` from each result. A new study passes every
  replicate count through `smoke_reps` and declares the bounds it covers
  in `COVERS`; a declared bound with no study is listed in
  `coverage_exemptions.json` (docs/Contributing.rst, "The coverage map").
  `python .github/calibration_plan.py since BASE HEAD` lists the studies a
  change touches; run those in full locally. A study no hosted runner can
  run in full is in `BY_HAND` (run by hand; in the smoke run all the same).
  A calibration-marked test too long for a release job (not a study) is
  in `WEEKLY_ONLY`: the weekly run only (on `dev`, so before a release),
  never a smoke job.
- The release run tests 3.12 in full; 3.11 and 3.13 skip the long tests
  (`ci/long_tests.txt`) and run a sample of the conformance suite
  (one parametrisation per test and case, and one not marked slow where
  that one is), and run in full weekly
  (`DECISIONS.md`, 17 Dec 2026). Refresh `ci/test_durations.json`
  from the `test-durations` artifact of a green release or nightly run
  (the mean over interpreters), or from a run's logs
  (`scripts/durations_from_logs.py`), then regenerate the list
  (`python scripts/long_tests.py > ci/long_tests.txt`). A test that
  fails on 3.11 or 3.13 and not on 3.12 goes in that script's
  `NEVER_SKIP`, and its module in `QUICK` (`actions.yml`).

## Running things

Python 3.11, 3.12 and 3.13 are supported (`requires-python = ">=3.11"`).
Do not use 3.12-only syntax. `pip install -r requirements_dev.txt`.

```bash
python -m pytest -n auto --run-ml                         # full suite
python -m pytest -n auto --run-calibration surpyval/tests/calibration
python -m pytest --run-scenarios surpyval/tests/scenarios
python -m pytest surpyval/tests/conformance -m "not slow" # ~40 s
python -m pytest surpyval/tests/conformance               # everything
python -m pytest --doctest-modules surpyval --ignore=surpyval/tests
python -m sphinx -b html -W --keep-going docs docs/_build/html  # needs .[docs]
black --check surpyval conftest.py scripts ci
isort --check-only surpyval conftest.py scripts ci
flake8 surpyval conftest.py scripts ci
mypy surpyval
```

On CI a push to `dev` takes about half an hour and the release run
about 2 hours or more (both estimated): it runs the whole suite, not the
quick tests alone, and, after the tests, the calibration smoke run.

The calibration studies take about 70 runner-hours in all (the smoke
run, nightly and on the release, takes minutes a job); run the studies a
change touches, not all of them. For a change,
run the tests for what it touches (`-k` on the conformance suite), its
doctests and lint; `scripts/check_all_pythons.py` covers numerical changes
on every interpreter.

A test's reference values must not depend on the platform: `np.longdouble`
is double precision on arm64 (Apple silicon) and Windows, so a reference
computed in it holds to 1e-16 only on x86-64 Linux. Use exact arithmetic
(`fractions.Fraction`) or a closed form instead.

## Rules that are easy to miss

- **Simulation and calibration tests are deterministic.** Seeds are fixed
  before the result is seen. Never change a seed, a tolerance or a sample
  size to make a test pass. A marginal or failing result is reported as it
  is, with the numbers, and investigated.
- **Scope.** SurPyval is a general statistics package for anyone with
  time-to-event data, not only engineers. Reliability test planning belongs
  here (`surpyval.test_planning`). Physics of failure does not. It is not a
  machine-learning framework, a Bayesian sampler or a deep-learning
  framework: survival trees and forests, penalised fits and prediction
  scores are in, as statistical models and measures; tuning, pipeline and
  cross-validation tooling, and boosting, are out. The one exception is
  `cross_validate=` on `dynamic_auc` / `dynamic_brier`, honest
  out-of-sample scoring of one model. Bayesian fits are closed form, grid
  and the Laplace approximation; sampling goes through PyMC
  (`surpyval.pymc`). No networks or training loops; `surpyval.torch` gives
  the likelihood as a loss. See `DECISIONS.md` (scope, 25 Nov 2026).
- **Every bound.** Each model aims to offer every bound type (`cb` methods
  and `on=` targets, likelihood-ratio, bootstrap). A missing one is a
  documented gap: the call refuses and says why and what to use instead,
  and the conformance registry declares only the `Bound`s a model has.
- **Refusals say what to do.** An error names the argument and the fix; a
  warning says what happened, with counts, and what to do about it
  (principles 2 and 22).
- A new public model is registered in the conformance suite, or
  `test_completeness.py` fails.
- Describe a user-visible change in `docs/changelog.rst` under the
  unreleased version.
