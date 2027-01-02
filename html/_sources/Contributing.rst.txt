Contributing
============

If you want to contribute to SurPyval, please do! Please review the current open `feature requests
<https://github.com/derrynknife/SurPyval/issues?q=is%3Aissue+is%3Aopen+label%3Aenhancement>`_ to see if your desired feature is in the requests. If not, please raise a new one to notify the community. We can assign the feature to you to branch and develop.

Setting up
----------

SurPyval supports Python 3.11, 3.12 and 3.13. From a clone of the repository,
install the package in editable mode with the test and development tools, and
the pre-commit hooks:

.. code-block:: bash

    pip install -r requirements_dev.txt   # installs -e .[tests] plus the tools
    pre-commit install

Code style is enforced rather than requested. The pre-commit hooks
(``.pre-commit-config.yaml``) run isort, pyupgrade (Python 3.11+ syntax),
black (line length 79), flake8 and mypy on every commit, and the lint job in
continuous integration runs ``flake8``, ``isort --check-only`` and ``black
--check`` on the ``surpyval`` package, ``conftest.py`` and ``scripts/``, and
``mypy`` on the package. flake8 also caps each function's McCabe complexity
at 25 (``max-complexity`` in ``pyproject.toml``): a function over it is split
into named steps. mypy reports a ``type:
ignore`` that silences nothing, a redundant cast and an ``==`` between types
that cannot be equal; an ignore needed under one Python's numpy stubs but not
another's carries the ``unused-ignore`` code as well. mypy is strict about
annotations: every function in the package must be type annotated
(``disallow_untyped_defs``); only the tests, ``conftest.py`` and ``scripts/``
are exempt.

**Which mypy result counts.** mypy's result depends on the Python it runs
under and on the versions of mypy and numpy, whose type stubs change from
release to release. The result that counts is the lint job's: Python 3.12
with a fresh install of ``requirements_dev.txt``, which pins mypy (2.4.1),
and then a numpy below 2.6: with the type stubs of numpy 2.6.0 mypy 2.4.1
does not finish on the package. The limit is in the lint job and not in
``requirements_dev.txt``, because the test jobs install the same file and are
to run on the newest numpy each Python has; the package was last checked
with 2.5.5. ``pandas-stubs`` is not part of that environment: with it
installed mypy reports errors in the pandas calls that the lint job does
not. The test packages (``hypothesis``, ``pymongo``) are part of it: without
them mypy cannot resolve the tests' imports. To run mypy as the lint job
does:

.. code-block:: bash

    python3.12 -m venv .venv-mypy
    .venv-mypy/bin/pip install -r requirements_dev.txt
    .venv-mypy/bin/pip install "numpy<2.6"
    .venv-mypy/bin/mypy surpyval

On Python 3.11 the newest numpy is 2.4, whose stubs give
``numpy.linalg.qr(a, mode="r")`` the wrong return type, so mypy reports one
error there (``"QRResult" has no attribute "T"``, in
``univariate/joint/_likelihood.py``). It is not a fault in the code; do not
silence it with a ``type: ignore``.

To run the tests as continuous integration does:

.. code-block:: bash

    python -m pytest -n auto --dist loadgroup --run-ml
    python -m pytest --doctest-modules surpyval --ignore=surpyval/tests

The first line is the test suite (``-n auto`` spreads it over your cores, and
``--run-ml`` includes the slow survival tree and forest tests, which are
skipped by default). ``--dist loadgroup`` runs the option sweeps'
property tests of one case's bound (``test_options.py``, one parametrize
id) in one worker (``_shared_unit`` in the root ``conftest.py``), so they
read the bounds one of them computed rather than each worker computing
them again; under the default ``--dist load`` the results are the same,
only slower. The first of those tests computes every bound the unit's
tests read, in a fixed order, on a fit of the unit's own, and the
results (or the exception a computation raised) are kept until the
unit's last test has run (``conformance/shared.py``), so no bound depends
on which tests ran before it. The second executes the ``>>>`` examples in the
docstrings and checks their printed output, so a docstring example is a
tested promise like any other.

A distribution's methods repeat their parameter entries, literally, in
every docstring, so the source reads the same as ``help()``. The class
states them once more in ``_param_docs``, and that is the copy to edit:
``python scripts/sync_docstrings.py --write`` rewrites the methods' copies
from it, and ``surpyval/tests/utils/test_shared_docstrings.py`` fails,
naming the class, method and difference, when a copy has drifted.
``--run-invariants`` opts in to a slower
combinatorial sweep of the parametric fitting paths, worth running after
changing a likelihood, an initial guess or an optimiser.
``--run-scenarios`` runs the practitioner scenario cards (see below).
``--run-torch`` runs the tests of the torch helpers (``surpyval.torch``),
where PyTorch is installed: it is not a dependency nor in
``requirements_dev.txt``, so these run in the release run's ``torch`` job
and nowhere else unless you install it and ask.
``--run-calibration`` runs the statistical calibration studies (confidence
interval coverage, test size and power, estimator bias; hours on four
cores now, so run a study, not all of them), which run in full weekly
on ``main`` and as a smoke run in the release run and nightly (see
"Calibration studies: weekly in full, a smoke run in the release" below;
``--calibration-smoke`` runs them as the release does). Each coverage
check prints one line per cell (``-rP`` shows them for
passing tests), and the run ends with a "pooled calibration coverage"
section: for every study and level, the mean coverage over its cells, the
gap from nominal in points and how many cells fall below. A shortfall of a
point or two in every cell passes each cell's check at a few hundred
replicates, and shows only there. It is a report; nothing fails on it.
They include ``test_refit_registry.py``, which draws data from every model in the conformance registry that can
simulate from itself and checks that the refits recover it (#397); a newly
registered model must be added to its ``PLANS`` or ``EXCLUDED``.
The property-based tests in ``surpyval/tests/properties`` run a short
derandomized search by default (under a minute);
``SURPYVAL_HYPOTHESIS_PROFILE=nightly`` makes it thorough (400 examples a
test). When one finds a failure, it prints a minimal example: pin it in
``surpyval/tests/properties/test_known_failures.py`` with the issue number.

Describe any change a user would notice in ``docs/changelog.rst``, under the
unreleased version at the top.

Where a test goes
-----------------

The tests are organised by feature. ``surpyval/tests`` follows the package
(``univariate/parametric``, ``univariate/regression``, ``recurrent``,
``degradation`` and so on), and each module in it covers one model,
estimator or behaviour: ``test_turnbull.py``, ``test_mcf.py``,
``test_information_criteria.py``. **A fix's regression test goes in the
test module of the feature it fixes, with the issue number in the test's
name** (``test_issue_310_lognormal_no_longer_runs_away``), so that the next
person to change the feature finds it beside the others. Do not start a
module for a round of fixes or a piece of work (``test_parametric_fixes3.py``,
``test_serialisation_round4.py``, ``test_tvc_phase2.py``): record the round
in the commit message and the changelog instead. Start a new module only for
a feature that has none yet. A data maker or helper that more than one
module needs goes in ``surpyval/tests/_helpers.py`` rather than being
copied. ``surpyval/tests/review`` and ``surpyval/tests/mutation`` keep the
per-module layout described below.

The conformance suite
---------------------

``surpyval/tests/conformance`` checks every public model against the same
battery of general properties. The models are listed once, in
``registry.py``; the property modules beside it run each registered model
through each property that applies to it:

- identities between its functions: ``sf + ff = 1``, ``Hf = -log sf``,
  ``df = hf sf`` (and the discrete analogue), ``qf(ff(x)) = x``, and the
  cumulative incidences of the causes summing to the all-cause ``ff``;
- vectorisation: a scalar, a 2-D and an empty query, a permuted query, and
  covariate rows evaluated together or one at a time;
- invariances of the fit: a change of time unit, a permutation of the data
  rows, counts ``n`` against the same rows repeated, and a covariate
  column multiplied by a constant (by ``fit`` and ``fit_tvc``, at scales
  from 1e-6 to 731: the likelihood reached must not change);
- valid values: probabilities in [0, 1] and monotone in time, no NaN at a
  valid time;
- that the derivatives a fit or its inference takes -- the gradient and
  Hessian of its likelihood in its search space, by autograd or the
  model's own, and the delta-method gradients behind a parametric ``cb``
  -- agree with finite differences at the fit (``test_derivatives.py``;
  the model classes that differentiate are listed in ``DIFFERENTIATED``,
  and the cases of those that do not in ``NOT_DIFFERENTIATED``);
- the missing-value rule (see :doc:`Conventions`), seed reproducibility of
  the random draws, a strict-JSON ``to_dict`` / ``from_dict`` round trip
  that keeps every prediction, and a ``pickle`` round trip of the fitted
  model and of each alternate fit path's (``test_pickle.py``);
- that the alternate ways of fitting a model (``fit_from_df``, a formula,
  ``from_params``, ``fit_tvc`` ...) agree with ``fit``, and, for a model
  class that declares its attributes (``DECLARED_ATTRIBUTES``), that every
  way of building it gives it the same attributes, each declared on the
  class (``test_attributes.py``);
- every option of every confidence bound, ``interp=`` value and estimation
  option (``test_options.py``; that each kind of bound a ``method=``
  asks for is offered or refused by name, and each spelling of it read
  alike, is checked with the engines answering at once, by an answer made
  up from the question, ``conformance/given.py``; a kind that a bound method
  of a model class offers and no case of it sweeps is worked out by its
  engine, but for the few of ``TOO_LONG_TO_WORK_OUT``, each with the test
  that works it out instead),
  behaviour outside the data
  (``test_outside_data.py``), that a fit which cannot converge says
  so (``test_convergence.py``), and that a covariate column the data
  cannot determine is aliased, not given an arbitrary coefficient
  (``test_aliasing.py``; a model with covariates declares its
  ``coefficients``);
- that a fit which maximises a likelihood says what it reached
  (``test_maximum.py``): its model's ``maximum`` is ``"verified"`` (only
  with a proof, its ``maximum_gap``), ``"not proven"`` (its answer passes the checks),
  ``"local maximum"`` (as good a maximum, of a likelihood known to be
  higher elsewhere), ``"unverified"`` or ``"no finite maximum"``, it
  gives the warning of one of the last two exactly when it is that one, and
  one of the first three has a zero gradient and
  a positive-definite Hessian of the likelihood at the reported
  parameters, or, for an additive hazards fit held on the boundary of its
  support (it warns so, and its model's ``held_at`` is not ``None``),
  nothing higher along that boundary. **A new likelihood fitter must
  set** ``maximum`` (``surpyval.utils.no_maximum.MAXIMUM_STATES``), from a
  check of its answer -- ``is_local_minimum``, or ``verify_or_polish`` for a search
  whose answer may need polishing -- with ``warn_unverified`` or
  ``warn_no_maximum`` where it does not pass, and
  ``surpyval.utils.no_maximum.reached`` for the word (``"not proven"``
  unless the fitter has a proof or an exact answer), and pass this
  property (a family's likelihood goes in ``SEARCHES`` there; a fit that
  is not a likelihood maximisation is excluded with the reason);
- that invalid input is refused with a ``ValueError`` naming the
  argument (``test_invalid_input.py``, principle 2): the fixture refitted
  with one argument made invalid at a time, and the fitted model called
  with a bad level, query, covariate shape or cause. The inputs are
  derived from the case (its fixture, its fitter's ``fit`` signature and
  ``support``, its ``estimators`` and ``bounds``), so a new model needs
  nothing but its registration; an input that is valid for it goes in
  that module's ``EXEMPT`` with the reason, and a refusal it does not
  make yet in ``KNOWN``;
- that it does not take its search's word for it
  (``test_stopped_searches.py``): every scipy search of the fit is stopped
  after one step and says that it succeeded, and what the fit then says of
  itself has to pass the same check;
- that every form of data is used or refused with the way out
  (``test_data_forms.py``, principle 1): the fixture given each letter of
  the data model and each censoring code it does not hold. A fit that has
  no argument for a letter refuses it by itself, naming the models in the
  table ``surpyval/utils/ways_out.py`` for its kind of model; a refusal
  you write (a censoring code your likelihood has no term for) takes its
  way out from the same table, ``who_takes("inspected", "regression")``.
  Where the same model is the right answer the case goes in ``SAME``, and
  where no model takes the data in ``NO_MODEL``, with the reason;
- that no raw numpy, scipy or autograd warning escapes the package, and
  each deliberate warning appears once (``test_warnings.py``);
- that every model spells the model-comparison values alike
  (``neg_ll()``, ``aic()``, ``aic_c()``, ``bic()`` and ``covariance()``
  methods, ``log_likelihood`` a value; ``test_comparison.py``), that each
  name a report reads is the same kind -- a method or a value -- on every
  model, and that every full-likelihood fit can be ranked by ``aic`` and
  ``bic`` (``test_surface.py``).

``test_completeness.py`` walks the public namespaces and fails for any public
class or fitter that is neither registered nor listed in ``OUT_OF_SCOPE``
with a reason. So **a new model is registered**: add a ``Case`` in
``registry_cases.py`` (the family helpers in ``registry_families.py`` --
``continuous``, ``regression`` and the rest -- do most of it), giving a small
deterministic fixture (``registry_fixtures.py``), the fit, how its functions
are called, and its alternate fit paths. ``registry.py`` gathers them,
applies the known failures and holds ``OUT_OF_SCOPE``; import from it. If a
property cannot hold for it, exclude it in ``exclude`` with the reason (a
step function has no density, a point mass no quantile inverse). If it should
hold and does not, that is a bug: list it in ``KNOWN_FAILURES``
(``registry_known_failures.py``) with a one-line
description, which makes it a strict xfail -- the suite stays green, and
turns red the day the bug is fixed, as the reminder to remove the entry.
Only a failure whose outcome depends on the numpy / scipy build (an
optimiser started far from the maximum) is listed in ``NON_STRICT`` as
well, so that either outcome passes.

The fast form leaves out the refits marked ``slow`` (the less common
variants of families whose main member runs); the full suite includes those:

.. code-block:: bash

    python -m pytest surpyval/tests/conformance -m "not slow"   # ~40 s
    python -m pytest surpyval/tests/conformance                 # everything

**When a bug is found, add the property, not only the test.** Each fix gets a
regression test for its own case; ask as well which general property the bug
broke, and if the battery does not check it yet, add it to the property
modules, so every registered model is checked for it from then on.

The properties enforce the package's :doc:`Design Principles`: the rules every
model keeps, each listed with the tests that check it. Review a change against
that list, and when a bug breaks a principle its check missed, extend the
check.

A model's DataFrame entry point and its saved dictionary
--------------------------------------------------------

Two methods most models have are written from declarations rather than
by hand.

**fit_from_df.** A ``fit_from_df`` names the columns of a frame in place
of the arrays ``fit`` takes, each column argument named after the ``fit``
argument it fills with a ``_col`` suffix (``_cols`` for several;
principle 21). Write its signature and docstring, and one line:

.. code-block:: python

    @takes_unit
    def fit_from_df(self, df, x_col, c_col=None, n_col=None, *, gaps=False):
        """..."""
        return fit_from_columns(self, locals())

``fit_from_columns`` (``surpyval.utils.dataframe``) takes the method's
own arguments, ``locals()`` called first thing: each ``<name>_col``
(``<name>_cols``) is the column (columns) read for ``fit``'s
``<name>``, one left at ``None`` is skipped, and every other argument,
and the ``**fit_options``, are passed to ``fit`` as they are. Every named
column is checked before any is read, a time column (``x``, ``xl``,
``xr``, ``tl``, ``tr``) refuses durations and dates, covariate columns
(``Z_cols``) are read as floats and name their coefficients in an
aliasing warning, and ``fit`` refuses a column it has no argument for.
The call declares only what differs: ``read=`` a reader for a column
read otherwise (``cause_column``, ``named_columns``), ``to=`` the
``fit`` argument of a column not named after it, ``design=True``
(with ``drop_missing`` or ``optional``) for covariates given as
``Z_cols`` or a ``formula``, and the method to call in place of
``fit`` (``"fit_bayes"``).

**to_dict and from_dict.** A model class that saves itself declares its
dictionary on ``SerialisableMixin`` and gets both methods from it:

.. code-block:: python

    class BuckleyJamesModel(SerialisableMixin):
        _model_tag = "BuckleyJamesModel"
        _model_kind = "a Buckley-James model"
        _fields = (
            Field("beta", ARRAY),
            Field("resid", ARRAY, attr="_resid"),
            Field("n_iter", INT),
            Field("data", rows_codec("Y", "delta", "Z", "w"),
                  attr="_data", optional=True, default=None),
            COVARIATE_META,
        )

The keys are written in the order declared. A ``Field`` is one
attribute under one key, written and read by its ``Codec`` (``ARRAY``,
``FLOAT``, ``INT``, ``TOLIST`` ...); a block written together is an
``Entry`` of its own (``Maximum()``, ``Weighted()``, ``SUPPORT``,
``PENALTY``, ``COVARIATE_META``). A key added later gets a ``default``
(the value a dictionary saved before it is read with), a renamed one its
``old_keys``, and, where an older release would misread a dictionary
holding it, ``since=`` the schema version that introduced it
(``_schema_version`` is the least for the whole class). A model built
by its constructor or ``from_params`` overrides ``_from_fields``,
taking from the values read what it is built from. Where the
``to_dict`` or ``from_dict`` documentation has an example, keep the
method, documented, as ``return declared_to_dict(self)``
(``declared_from_dict(cls, model_dict)``), so its example stays a
doctest. A change to a declaration must not change a saved file: the
refactor snapshot (below) records every registry case's ``to_dict``,
and a dictionary the previous release wrote must still read.

Practitioner scenario cards
---------------------------

The conformance suite checks that each model keeps its contract; it does
not check that the models add up to an answer. ``surpyval/tests/scenarios``
does: each module is a *card*, an end-to-end study a reliability engineer
runs, on data simulated from a known truth in the shape it arrives in the
field -- a maintenance system's date table with inspections and a records
start date, a Nevada chart of warranty returns, the readouts of an
accelerated test, a growth test of several prototypes. A card names a
persona and the questions the standard references ask of that kind of
study (Meeker and Escobar, Nelson, Abernethy, MIL-HDBK-189C, IEC 61508),
then answers them through the public API only.

Each answer is checked against an *oracle*, never against the package
itself:

- the truth the data were simulated from, inside the fit's own
  confidence interval (each card has a fixed seed, so this is
  deterministic);
- an independent likelihood written in the card with numpy and scipy
  (``scenarios/_oracles.py``): the maximum the package reports must be the
  maximum;
- an equivalent parameterisation: the same model written two ways (an
  accelerated life model and an AFT model on transformed stresses; a
  covariate in two units) must reach the same likelihood.

A question the package cannot yet answer without the analyst writing the
method by hand is a strict xfail whose reason is led by its issue. When
the issue is fixed the test passes and the strict xfail turns the run red:
update the card to the API the fix chose, with an oracle for the answer.
A gap whose API cannot be guessed is written in the card's docstring with
its issue instead. (The first cards found fourteen such gaps -- a bound
on the demonstrated MTBF of a growth test, a B10 by operating condition,
a forecast from each unit's own repair history, among others; #570-#583.
Each is now answered, and checked, through the API its fix chose.)

The cards take seconds with ``--run-scenarios``, and the release pull
request's full run runs them on 3.12. Add a card
for a kind of study the package claims to support but no card covers;
its first run is a practitioner review of that part of the package, and
the issues it files become its xfails.

Proving a refactor changed nothing
----------------------------------

A refactor (moving, merging or splitting code) must not change what the
package computes or says. ``scripts/refactor/snapshot.py`` records a
snapshot of it before the change and another after, and compares them:

.. code-block:: bash

    python scripts/refactor/snapshot.py record /tmp/before.json
    # ... make the change ...
    python scripts/refactor/snapshot.py record /tmp/after.json
    python scripts/refactor/snapshot.py compare /tmp/before.json /tmp/after.json

A snapshot holds, for every case in the conformance registry: the fitted
parameters, ``neg_ll``, ``aic`` and ``bic``, every function at the
registry's query, every confidence bound the case declares (each side and
``on=``), ``to_dict()``, ``repr`` and ``summary()``, the warnings each call
raises, each alternate fit path, and the error each of a corpus of invalid
inputs raises. It adds the fits the registry does not reach (time-varying
covariates, seeded bootstraps, recurrent data mixing every kind of
censoring), the public API (names, signatures and defaults), the modules
``import surpyval`` loads, and the IDs of the collected tests and
doctests. It takes two to three minutes on two cores (``-j`` sets the
workers; ``--full`` adds the likelihood-ratio bounds the conformance suite
runs only in the full suite, about two minutes more). ``--lr`` records,
in place of all that, every likelihood-ratio bound the registry declares
at each level of the option sweep (``alpha_ci`` of 0.01, 0.05 and 0.2)
and each side, then one-sided at 0.8 and 0.95 (a bound on the far side
of the estimate, the other side's at 0.2 and 0.05) and every side at 1e-10 (a critical value far out), with each call's seconds beside it, which ``compare``
leaves out: a change to the likelihood-ratio searches compares these.
They take hours (about 11,000 s of work, an hour and a half on two
cores), so record them with ``--parts``, which keeps each case's record
in a directory as it finishes; if the run is stopped, the same command
goes on where it left off, and writes the snapshot once every case is
in. Record the baseline from the base commit in a worktree of its own
(one BLAS thread is set by the script):

.. code-block:: bash

    git worktree add --detach ../base origin/<base branch>
    python ../base/scripts/refactor/snapshot.py record /tmp/lr-before.json \
        --lr -j 2 --parts /tmp/lr-before
    python scripts/refactor/snapshot.py record /tmp/lr-after.json \
        --lr -j 2 --parts /tmp/lr-after
    python scripts/refactor/snapshot.py compare /tmp/lr-before.json \
        /tmp/lr-after.json

``--only`` records some cases alone (the ones a change can reach).

A change that moves likelihood-ratio bounds is judged against
``scripts/refactor/lr_reference.py``, a reference profile and region
extreme that share no minimiser with the searches (``DECISIONS.md``, the
step-2 tolerance): seed it with the old and the new searches' own points
(``starts``), as the region can run out along valleys a search from the
fit alone does not reach.

What blocks: a bound that moves inward, or a new answer that a reference
shows to be short of the region's extreme without a warning, at
``alpha_ci`` from 0.2 down to 1e-6. Every move beyond tolerance at those
levels needs a checked reason. Below 1e-6 (the ``--lr`` record's 1e-10
level among them) a change must only keep each bound finite or an honest
edge, never NaN, never raising, and either moving outward as ``alpha_ci``
shrinks or warning; a shortfall found there is filed as a follow-up and
does not hold the change (``DECISIONS.md``, "What a likelihood-ratio
bound promises", 17 Dec 2026).

Floats are stored exactly, so ``compare`` is bit-exact unless given
``--rtol``. A pure move or merge must compare clean. Splitting a function
into steps may change results by at most ``--rtol 1e-12``, with the reason
for each difference given in the pull request. A change that is meant to
alter the API (a removed name, a new method) shows only in the ``api``
section; say so. The snapshot depends on the numpy and scipy build, so
compare snapshots recorded in the same environment, and with the same
version of the script (copy it aside if the change edits it). The snapshots
themselves are not committed.

Likelihood-ratio bounds on random data, weekly
----------------------------------------------

``scripts/lr_bounds_check.py`` draws new data each week, fits distributions
and Weibull regressions of two and three parameters, and compares their
likelihood-ratio bounds at 80%, 95% and 99% with a scan of the whole
likelihood region, on likelihoods written in the script. It uses nothing of
``surpyval._likelihood_ratio``. A bound further than 0.1% from the region's
end that came without a warning, and is not a known limit
(:doc:`Trusting a Bound`), turns the ``lr-bounds`` job of
``.github/workflows/calibration-weekly.yml`` red, and so does a call that
raised or did not finish, or a data set with no result. (The refusal of an
offset fit whose likelihood is unbounded is counted by itself.) That is a
finding to report; it blocks nothing. The seed is the ISO year and week, and
the log gives the data, the call, both numbers and the command that runs one
data set again:

.. code-block:: bash

    python scripts/lr_bounds_check.py --seed 202652 --only 17

The schedule uses the workflow file on ``main``, so the job runs by itself
once a release has brought it there. The script can be run at any time,
with ``--seed`` for a given week's data.

When a known limit is fixed or added, change ``known_limit`` in the script
with the page.

The bounds matrix
-----------------

:doc:`Bounds Matrix` is generated by ``scripts/bounds_matrix.py`` from calls
cached under ``--cache``: ``collect`` calls every declared bound of every
registry case (an hour or more; ``--jobs 2`` at most on a shared machine; it
resumes where it stopped), then ``extras``, ``recheck`` and ``recall``
(minutes), ``retime`` (with the machine to itself), and ``build --commit <dev
sha>`` classifies them and writes ``docs/_data/bounds_matrix.json`` and the
page (without ``--commit`` the page is stamped with ``HEAD``, which on a branch
is not ``dev``'s); ``render`` rewrites the page from the JSON alone.
``annotate`` marks, in the committed JSON, the offered cells a user can check
on their own fit with ``coverage_check`` (and the reason where they cannot),
fitting only the fixtures of the classes that have the check, and renders;
``build`` does the same, and the page then lists them under "What a user can check". A pull
request that adds a registry case, or changes the bounds of a few, needs no
cache of the others: ``collect --case NAME`` (then ``extras``, ``recheck``,
``recall`` and ``retime`` with the same ``--case``), and ``build --into``,
which puts the cases of the cache into the committed JSON and leaves the rest
of it, its commit and its date as they are (without ``--into`` every case that
is not in the cache is dropped):
``surpyval/tests/test_bounds_matrix.py`` fails, naming these commands, when a
case is missing from the JSON or the page is not the JSON's rendering. A
reference is credited only when it is recorded in the script's
``REFERENCE_TESTS`` (the same test checks each recorded test exists): add the
entry with the test that adds the reference. A coverage study says itself what
it covers (below); ``studies`` marks its cells in the committed JSON and
renders.

The coverage map
----------------

:doc:`Coverage Map` says which bounds the registry declares have a calibration
study, and :file:`surpyval/tests/test_coverage_map.py` keeps it true: it fails
when a declared bound has neither a study nor a listed exemption. The pieces:

- **Each study declares what it covers**, in ``COVERS`` beside its ``MODULES``
  (``surpyval/tests/calibration/_covers.py`` says what a declaration claims),
  or, with ``no_registered_bound``, why it covers none.
- **The exemptions** are ``surpyval/tests/calibration/coverage_exemptions.json``,
  one line a case and bound. ``no study yet`` is a gap, written down. ``same
  bound`` is a bound that is a studied one transformed, end for end, and names
  it: ``ff`` and ``Hf`` from ``sf``, only where the conformance suite checks
  that they are (``test_ff_and_Hf_bounds_are_the_sf_bounds_transformed``).
  There is no third reason: another model, another option or another kind of
  bound is another study.
- **The page** is written by ``python scripts/coverage_map.py``, from the
  registry, the declarations and the exemptions; nothing is fitted.

After a study is added or changed, or the registry declares a new bound:

.. code-block:: bash

    python scripts/coverage_map.py exempt   # the list again; prints what is new
    python scripts/coverage_map.py          # the page
    python scripts/bounds_matrix.py studies # the (c) marks of the bounds matrix

Read what ``exempt`` prints as new: each is a bound users are offered whose
coverage nobody has measured. Say so in the pull request, or write the study.

The proof record
----------------

:doc:`Proof Record` says of each model and measure whether a best answer
exists, how many peaks there can be, whether a climb reaches the best and
whether the fit in hand is it. A claim is called *proven* only where Lean has
checked the whole of it, for every model and all the data of the row, and the row
names the Lean theorems (``lean``). What Lean has of each theorem of the documentation is
listed in ``LEAN`` in ``surpyval/utils/theorems.py``: a new Lean theorem goes there, with
what it leaves out. (``python scripts/lean_notes.py`` puts there what the notes of the
Lean files, ``docs/proofs/lean/notes``, say of a page, once somebody who did not write them
has compared them with it.) A claim that rests on theorems written out in the documentation
(``proofs``, checked to be on their page with their proofs) is *worked out, not checked by
Lean*, whoever has read them, and one without a theorem is *argued*. The words come from
these names alone: a text of the record that holds "proven" fails. ``READ`` in the same
file lists the theorems that somebody who did not write them has read; one that is changed
comes off it. What only samples support is *open*.

The same holds for everything that SurPyval says to its users, in a message, a docstring or
``model.maximum_check()``: **what is new is called proven only where Lean has checked it.**
Until then say that it is worked out, and not checked by Lean. So a new theorem goes into
``READ``, which the package asks before it says the word, only together with its entry in
``LEAN``. The theorems that were in ``READ`` before this rule (31 December 2026) are in
``surpyval/tests/conformance/waiting_for_lean.toml``. What rests on them is still called proven,
while they are put into Lean one page after another. None is added to that file, and one comes off
it once Lean has all of it; ``conformance/test_proof_record.py`` checks both.

The record is made from
``surpyval/tests/conformance/proof_record.toml``, whose top says what
a row holds, and ``conformance/test_proof_record.py`` holds each row to what
the registered fits say of themselves: a proof that is added, or lost, fails
there until its row says so. A new registered case goes in a row too.

To add a proof that a model has a best answer, or a slower proof that the fit
is it, write a function of the fitted model and add a line to ``PROOFS`` in
``surpyval/utils/maximum_check.py``, whose documentation says what the function
returns. ``model.maximum_exists`` and ``model.maximum_check()`` read that
table. Then change the row, and write the page again:

.. code-block:: bash

    python scripts/proof_record.py

``PROOFS`` and the record are in the same groups, one for each kind of model.
Add at the end of a group, so that branches merge. The page itself is never
merged by hand, nor are the tables in ``docs/solution_tables``: take either side,
finish the merge of ``proof_record.toml``, and run the script again. The list of
theorems that are read has a line for each page, also for pages that are still
to come. Once every part is merged ``python scripts/proof_record.py --pages``
has to find none missing.

The same file has the tables of :file:`docs/When a Fit Has a Solution.rst`, at
its end, a ``[[line]]`` for each line. The script writes them to
``docs/solution_tables``, and the page, whose text is by hand, includes them. The
state of each kind of row and truncation, for one sample, is held to a fit to
standard data; ``checking`` lists what is with a reader.

Mutation testing
----------------

Coverage shows that a line ran, not that a test would notice if it were
wrong. ``scripts/mutation/run.sh <module>`` (mutmut; see
``scripts/mutation/README.md``) changes a module one small edit at a time --
``<`` to ``<=``, a dropped argument, ``side="right"`` removed -- in a copy of
the repository, and reruns the tests that reach the changed function; an
edit no test notices is a *surviving mutant*. It takes hours (2.5 to 3.5 for
the non-parametric module on two workers), so run it after a large change to
a module or before a release, not on a pull request, and record the score in
the README.

Triage every survivor: a plausible bug no test would notice gets a test --
preferably a conformance property that covers every model, else one in
``surpyval/tests/mutation/test_<module>_kills.py``; a change with no
observable effect is *equivalent*; code whose mutants can never be observed
is a simplification candidate; a survivor that shows a bug is pinned as a
strict xfail with its issue number. ``scripts/mutation/recheck.py`` checks
new tests against the survivors in minutes. A fixture that caches results
across tests hides mutants from mutmut: the plugin clears the conformance
caches, and a new cache needs the same.

Reviewing a module by bug class
-------------------------------

Tests find what someone thought to check; a review looks for what nobody
did. Review a module against the kinds of bug this package has actually
had, choosing modules by lowest branch coverage and by how often they have
been fixed (``git log --follow -p <file>``). Run

.. code-block:: bash

    python -m pytest --cov=<package path> --cov-branch \
        --cov-report=term-missing <its tests>

and read the uncovered branches first. Then, for each public function and
each entry point that reaches it, try:

1. **Ties**: an event and a censoring at the same time; events tied among
   themselves; an interval endpoint equal to an exact time.
2. **Order**: unsorted rows; unsorted or duplicated queries.
3. **Endpoints**: the first and last piece, a query exactly on a boundary,
   a start before or at 0, x = 0.
4. **Degenerate values**: NaN, inf and empty input, in the data and in the
   queries; probabilities outside [0, 1].
5. **Tails and scale**: 1e-6 and 1e6 times the natural scale; ``log_*``
   functions against the logs of the plain ones; a special case (e.g. an
   exponentiated Weibull with mu = 1) against its parent distribution.
6. **Shapes**: scalar, 1-D, 2-D and empty queries; array parameters where a
   docstring allows them.
7. **Counts**: ``n = k`` against k repeated rows.
8. **Truncation**: ``tl`` / ``tr`` at, just inside and outside an
   observation.
9. **Reference software**: R ``survival``, ``cmprsk``, lifelines and
   scikit-survival, minding each one's reporting convention.
10. **Entry points**: ``fit``, ``fit_from_df``, ``from_dict`` / JSON and the
    ``fit_from_*`` helpers.
11. **User-supplied names and labels**: collisions with attribute names;
    tuple and mixed labels.
12. **Messages**: every error names the argument (principle 2), and no raw
    numpy warning escapes (principle 22).

A suspected bug counts only with a numerical reproduction. Pin it as a
strict xfail whose reason starts with its issue number in
``surpyval/tests/review/test_<module>_review.py``, and where it breaks a
general property, add that property to the conformance suite so every
model is checked for it.

Branching and releases
----------------------

SurPyval uses a two-tier branch model to keep continuous integration and the
documentation build from running on every change:

* **main** is the release branch. It is only updated at a version release,
  and pushing a ``v*`` tag to it publishes the package and rebuilds the hosted
  documentation.
* **dev** is the long-lived integration branch. Feature work is done on a
  short-lived branch and opened as a pull request into ``dev``.
* At release time ``dev`` is merged into ``main`` in a single pull
  request and the new version is tagged. Either push the tag, or run the
  publish workflow by hand on ``main`` (``gh workflow run publish.yml
  --ref main -f version=0.25``): it publishes first, then creates the tag
  and a GitHub Release itself, so no tag needs pushing. ``-f dry_run=true``
  checks and builds only.

Versions have two parts, ``MAJOR.MINOR`` (``0.22``, tagged ``v0.22``), since
0.22; earlier releases had three. Every release, fixes only or not, takes the
next minor number. A name deprecated in one release is removed in the next
(``REMOVED_IN`` in ``surpyval/utils/deprecation.py``), and a test fails once
the version reaches it while the old names are still accepted. A
deprecation the maintainer gives longer is listed with its release in
``SCHEDULED_REMOVALS`` (``check_ph`` was, until its removal in v0.28) and
warns through ``scheduled_removal``; its own test fails once that release
is reached.
The rules users rely on are in the :doc:`Deprecation Policy`; the steps
are below.

Deprecating and removing a name
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A public name (see the :doc:`Deprecation Policy` for what is public) is
never removed or renamed in one step:

1. **Deprecate it.** Keep the old name working with a warning that names
   the new one, using the helpers in ``surpyval/utils/deprecation.py``:
   ``renamed_arguments`` for an argument, ``RenamedAttribute`` for an
   attribute, and ``renamed_name`` from a module's ``__getattr__`` for a
   class or function. A name deprecated in the release being prepared is
   removed in the release after it: pass ``removed_in=REMOVED_IN_NEXT``
   (``REMOVED_IN`` holds the release that removes the names the last
   release deprecated). A longer window, chosen by the maintainer, goes in
   ``SCHEDULED_REMOVALS`` with ``scheduled_removal``. Add a line under
   **Deprecated** in ``docs/changelog.rst`` naming the replacement and
   the release that removes the old name.
2. **Remove it** in that release. ``test_removed_arguments.py`` fails once
   the version reaches ``REMOVED_IN`` (or a ``SCHEDULED_REMOVALS``
   release) while a shim is left. Delete the shim, its tests and its
   documentation, and add a line under **Removed**.
3. **Leave a hint.** Register the old name in
   ``surpyval/utils/removed_names.py`` so that using it raises the error
   Python would, naming the release and the replacement: a
   ``RemovedName`` class attribute for a model attribute,
   ``REMOVED_TOP_LEVEL`` for a name in ``surpyval``, ``removed_arguments``
   for an argument, or a subpackage ``__getattr__`` that raises with
   ``removed_message``. An entry is dropped once the old name has been
   gone for a release or two (with ``--update --force`` for the public
   surface list, below, if the name is listed there).

``surpyval/tests/test_public_surface.py`` holds this in place for the
public namespaces. ``surpyval/tests/public_surface.txt`` lists every
public name, and the test fails when a listed name has gone without a
deprecation warning or a removal hint, and when a public name is not in
the list. After adding a public name (with a line under **Added**), or to
drop a name whose removal hint has been retired, regenerate the list and
commit it with the change:

.. code-block:: bash

    python -m surpyval.tests.test_public_surface --update

It prints each name it adds and drops, and refuses to drop a name with no
deprecation or hint unless given ``--force``. A helper that should not be
public gets a leading underscore instead (or, in a namespace with an
``__all__``, is left out of it).

A change of behaviour that cannot carry a warning (a corrected result, a
new default, a convention made consistent) is listed under **Changed** or
**Fixed** with how much the numbers move; where it changes what a saved
model means, the model is converted as it loads (as 0.27 does for the
distributional regression's coefficient signs).

Continuous integration (``.github/workflows/actions.yml``) runs on a **pull
request from dev into main**, and nightly; not on pull requests into ``dev``
and not on pushes to any branch. A pull request run tests the pull request's
merge result, and each new push to ``dev`` cancels the pull request's
out-of-date run, so only the latest ``dev`` is tested. Before pushing a
change, run the tests for what it touches with the commands under "Running
things" above; the full suite runs in the release run (or locally when the
maintainer asks for it).

Two kinds of pull request from ``dev`` into ``main`` exist, one at a time
(GitHub allows one open pull request between the same two branches): the
**CI check of dev**, a *draft* that is never merged, which tests each push
to ``dev``; and the **release**, which is not a draft. The workflow's
``plan`` job tells them apart by the pull request's draft state
(``DECISIONS.md``, 19 Dec 2026): a draft gets
the push set below, and anything else the full release set, so a release can
never run the reduced set by mistake (a draft cannot be merged). To release,
close the draft check and open the release pull request, not as a draft.
Once the publish workflow has finished, reopen the draft check of dev (or
open a new one, as a draft): with none open, a push to ``dev`` runs nothing.
Not sooner: a draft's run at the released commit would be the latest there,
and the publish workflow refuses a run of the reduced set.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Event
     - Jobs
   * - Pull request into ``dev``
     - none
   * - Push to ``dev`` (the draft pull request into ``main``)
     - a limited set: lint; the tests recorded at under 2 seconds, and
       those with no recorded time (``--quicker-than=2``), on 3.12 (four
       parts that run at once), and on 3.11 and 3.13 (one part each) those
       of the conformance sample not marked slow
       (``-m 'not slow' --conformance-sample``) and of the modules in
       which a part on 3.11 or 3.13 has failed and none on 3.12 (the
       list is ``QUICK`` in the ``plan`` job); the docstring examples on
       3.12; the quicker tests of the PyMC helpers; the torch helpers;
       the wheel check and the documentation build. No coverage and no
       calibration smoke run. About half an hour (estimated). See "What a
       push does not find" below
   * - Pull request into ``main`` that is not a draft (the release)
     - everything: the whole suite on 3.12 (twelve parts; it measures
       coverage), and on 3.11 and 3.13 without the long tests and with a
       sample of the conformance suite (eight parts and six; see "The 3.11
       and 3.13 subsets" below); the docstring examples on each
       interpreter; every test of the PyMC helpers; the other jobs of a
       push; and,
       once the test parts have finished, every calibration study as a
       smoke run and the scenario cards (on 3.12, in jobs that run at
       once). About 1 h 50 min to 2 h 40 min (estimated, waits for
       runners included)
   * - Nightly (set for 11:47 UTC; GitHub starts it some hours later), on
       ``dev``
     - the whole suite on 3.12 (twelve parts, with coverage), the larger
       3.11 and 3.13 sample, the docstring examples on 3.11 and 3.13 and
       every test of the PyMC helpers; then the calibration smoke run. A
       scheduled run uses ``main``'s copy of the workflow, so the whole
       suite runs at night only once the release of 0.37 has brought it to
       ``main``; until then the night runs the sample and the smoke run,
       and the release alone runs the slow tests on 3.12
   * - Weekly (Saturdays, 14:00 UTC), and by hand
     - ``.github/workflows/calibration-weekly.yml``: every calibration
       study in full on ``main`` (the released code), and on ``dev`` the
       whole test suite on 3.11 and 3.13, the weekly-only tests
       (``WEEKLY_ONLY``) and the likelihood-ratio bounds check on random
       data (above). It reports; it gates nothing
   * - Merge into ``main``
     - none in this repository; Read the Docs rebuilds the hosted
       documentation
   * - Push of a ``v*`` tag
     - ``.github/workflows/publish.yml`` checks that the tagged commit is
       the merge of a pull request into ``main`` every job of whose run
       passed on the code released (see below), and that the tag matches
       the version in
       ``pyproject.toml``; it then builds the package and publishes it to
       PyPI. It runs no tests of its own. Read the Docs builds the tagged
       documentation
   * - Publish workflow run by hand on ``main``
     - the same checks and publishing, for the version typed in (which
       must have no tag and no PyPI release yet); then it creates the tag
       and a GitHub Release

**What a push does not find** (the maintainer's decision of 28 December
2026, DECISIONS.md). A green push does not say that the suite passes: a fault
that only a test of 2 seconds or more shows is not found until the nightly
run, or the release. By the times of 22 December a push leaves out 12,205 of
80,475 tests, 15% of them with 95% of the suite's time: 5,256 that take 2
seconds or more, and 6,949 that share what they compute with
others and take as long together (nearly all in the sweep of every bound's
options, ``conformance/test_options.py``). Among them are about a third of the
tests of likelihood-ratio bounds, nearly half of those of the joint models
and half of that sweep. So run the
tests for what you changed before you push, the slow ones too, and read the
nightly run. A test that shares what it computes with others
(``SHARED_BY_MODULE`` and ``SHARED_BY_PARAMETER`` in the root
``conftest.py``) is left out where they take 2 seconds or more together. A
new test, one with no recorded time, runs on every push until the recorded
times are refreshed, however long it takes.

**A night that fails.** Where a job of the nightly run failed or was stopped (at
its time limit, say), ``.github/workflows/failed-night.yml`` opens an issue,
"The nightly test run on dev failed", with the commit, the link to the run, the
jobs and the tests that failed (``ci/report_failed_night.py``). While that issue
is open, the next failed night adds a comment to it. Mend the faults on ``dev``,
then close it. A pull request or a release opens none. It works from the release
that brings it to ``main``; run by hand from the Actions tab with the number of
a nightly run, it tells of that one, which is also the way to try it.

The publish check reads the release pull request's latest run, so that run
must be a release run with no job skipped: a release run skips none. A job
that runs less on a push has another name there (``quick``), so its pass on
a push never counts for the release.

**What counts as a pass.** For each job of the latest run at the release
pull request's head, the publish workflow takes the job's most recent result
(a success or a failure; a cancelled or skipped attempt is no result) from a
run of the pull request at its head, or at an earlier head whose tree is
identical to the head's outside ``.github/`` (the CI configuration, the
calibration grouping included). That result must be a success, so a job new
or renamed at the head must pass at the head, and a change to anything that
ships or is tested needs a new run. The publish run logs which run each
job's pass came from. A change to CI configuration alone therefore needs
only its new or changed jobs run (re-run them in the run at the head), not
the whole release run. The run at the head must still get as far as its
calibration smoke jobs: they are created once the test parts finish, and the
publish workflow refuses a run that has none.

The release set runs once per release, on the release pull request. That
run tests the pull request's merge result, so a
failure is found before ``main`` changes: fix it on ``dev`` (the
pull request picks the fix up) and merge the release when the run is green.
Waiting on the full suite at every step made a release take hours.

Every job in both workflows has a time limit (``timeout-minutes``, about
twice its usual time), and the test suite, the conformance suite and the
calibration studies have a per-test limit too (pytest-timeout), so a test
that hangs fails with its name and stack instead of holding the release.
**The 3.11 and 3.13 subsets** (the maintainer's decision of 17 December
2026, DECISIONS.md). The release run runs the whole suite on 3.12 only. On
3.11 and 3.13 it leaves out the long tests, those listed in
``ci/long_tests.txt`` (``--skip-listed``): every test outside the
conformance suite whose recorded time is over a minute, written by
``scripts/long_tests.py`` from ``ci/test_durations.json``. Of the
conformance suite it runs one parametrisation of each test per registered
case (``--conformance-sample``, the one whose id has the smallest CRC-32),
so every model meets every conformance test on every interpreter. The
weekly run runs the whole suite on 3.11 and 3.13, so a failure there only
on those interpreters is found within the week. When you refresh the
recorded times, regenerate the list too and commit both
(``python scripts/long_tests.py > ci/long_tests.txt``);
``surpyval/tests/test_long_tests.py`` fails while they disagree. By the
times of 17 December the subsets take about 12 test-hours an interpreter
against about 28 for the whole suite. The first run so split took 1 h 56
min (the run before, 1 h 52 min), its tests about 25 to 30% slower on every
interpreter; what would shorten it further is in DECISIONS.md (17 Dec). This
larger sample runs on the release and nightly; a push to ``dev`` runs one
part on each of 3.11 and 3.13: of the sample, the conformance tests not
marked slow and the modules listed in the ``plan`` job's ``QUICK``, those in
which a 3.11 or 3.13 part has failed and no 3.12 part did (the runs and
causes are in DECISIONS.md, 19 Dec), and of all these the tests recorded at
under 2 seconds. Everything that part runs is in the
larger sample too: where the parametrisation the sample chooses is marked
slow, it keeps the first that is not as well. The tests that failed so are
also in ``NEVER_SKIP`` in ``scripts/long_tests.py``, which keeps them off the
list of long tests however long they take. When a test fails so again, add it
there and its module to ``QUICK``.

The suite's parts per interpreter are balanced by recorded test times
when ``ci/test_durations.json`` exists, and split by a hash of the
test id otherwise; the option sweeps' tests of one case's bound always
share a part. With recorded times, a part runs its tests recorded at a
minute or more first, longest first, so a long test does not start near the
part's end. A part's job limit is its time plus the per-test limit (40
minutes) plus a margin, so a test that hangs fails by its own name first.
A test stuck in C code that holds the GIL (which the per-test limit's thread
cannot interrupt) is named in the log by ``faulthandler_timeout``, a minute
after the per-test limit.
Each release run records the times: download its
``test-durations`` artifact (from the ``coverage`` job; each test's mean over
the interpreters that ran it) and commit it as
``ci/test_durations.json`` to refresh the balance, with the list of long
tests regenerated from it. Take it from a green release or nightly run: a
push times its quick tests alone and merges nothing. By
``gh api``: list the run's artifacts
(``gh api repos/derrynknife/SurPyval/actions/runs/RUN/artifacts``) and
download ``test-durations`` with
``gh api repos/derrynknife/SurPyval/actions/artifacts/ID/zip > times.zip``;
``scripts/merge_test_durations.py`` over the per-part
``test-durations-<version>-<part>`` artifacts gives the same file. A test added since
counts as the mean recorded time. Refresh the file whenever a release run's
slowest part comes near an hour, and after a change that makes many tests
slower or adds many slow ones: on the 0.33 release run a third of the
suite's time was in tests the file did not have, and one part ran into its
job's limit. Locally:

.. code-block:: bash

    python -m pytest -n auto --dist loadgroup --shard=2/12 \
        --shard-durations=ci/test_durations.json \
        --store-durations=times.json

The log of such a run also ends with the time of each test of a second or more.
``scripts/durations_from_logs.py`` makes the file from the logs of a run of
the whole suite on 3.12, where the artifact cannot be had (a part failed, or
you cannot download it): it takes those times, keeps the recorded ones of the
tests under a second and of those that failed, and gives a new quick test the
mean of the first. Its head has the commands.

Both files are in ``ci/`` and not in ``.github/``: they decide which tests a
part holds, and the publish workflow takes a part's pass from an earlier head
that differs in ``.github/`` alone. With other times the parts hold other
tests, so all of them must run again. (``.github/`` has links to them until
the release of 0.37: the nightly run is ``main``'s copy of the workflow on
``dev``, and that copy looks for them there.)

The parts balanced by the recorded times depend on the interpreter and on
the packages installed, so run every part in one environment, as CI does. To
spread a run over machines that differ, leave ``--shard-durations`` out: a
test's part then depends on its id alone, and no test falls between two parts.

Every change is tested locally by the tests for what it changed, before it is
pushed:

* the test modules covering the code touched, and the conformance tests for
  the models it touches (``surpyval/tests/conformance``, filtered with
  ``-k``);
* the doctests of the modules touched
  (``python -m pytest --doctest-modules <module>``);
* lint, formatting and ``mypy``, as the lint job runs them;
* the documentation pages that call what changed, when a public function's
  behaviour changes (documentation cells call the real API);
* for a numerical change, its tests on more than one interpreter.
  ``scripts/check_all_pythons.py`` runs the whole suite on 3.11, 3.12 and
  3.13; the environments it keeps in ``.venvs/`` (git-ignored) run any
  selection:

  .. code-block:: bash

      python scripts/check_all_pythons.py 3.11   # create .venvs/py3.11 once
      .venvs/py3.11/bin/python -m pytest surpyval/tests/univariate/parametric

Calibration studies: weekly in full, a smoke run in the release
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Calibration reports; it does not gate releases (the maintainer's
decision of 15 December 2026, ``DECISIONS.md``). The full studies, about
70 runner-hours, run weekly on ``main``
(``.github/workflows/calibration-weekly.yml``, Saturdays 14:00 UTC, or
by hand from the Actions tab), in the groups of
``.github/calibration_plan.py`` (``studies``: ``all`` but the
weekly-only groups, which run on ``dev`` so that those correctness tests
run before a release). They run on ``main``, not
``dev``, so that ``docs/Coverage.rst`` reports the coverage of the
released code (the maintainer's decision of 18 December 2026): each
weekly result reaches the docs through a pull request into ``dev`` that
regenerates the page with ``scripts/coverage_tables.py`` and names the
release and the ``main`` commit it measured. A scheduled run uses
``main``'s copy of the workflow, so a change to it takes effect from the
next release. Each job's summary lists every
check's line and the pooled coverage, and its log is kept for 90 days. A
red weekly job is a finding: report it with its numbers and investigate
it on ``dev``; it blocks no release. A change on ``dev`` is measured by
the weekly run only once it is released, so run the studies it touches
in full locally (below). Coverage is documented per method
from the latest full results.

The release pull request, and the nightly run on ``dev``, run every study
as a **smoke run** (``SURPYVAL_CALIBRATION_SMOKE=1``, or
``--calibration-smoke`` locally): the same study, seeds and code at a few
replicates (20, or fewer where a replicate takes minutes), in about twenty
jobs of minutes each (``calibration_plan.py smoke``), started once the test
parts have finished so that they do not wait for runners with them. A push
to ``dev`` does not run it (the maintainer's decision of 19 December 2026):
a grossly wrong result is seen within a day on ``dev`` (once the nightly run
is on ``main``, from the next release) and always before a release. It shows that every study runs and that
nothing is grossly wrong -- an implementation bug, never a statistical
shortfall: a rate or coverage fails only if it is further from its target
than max(0.15, 5 Monte Carlo standard errors) plus the study's slack, a
standardised bias only beyond max(1, t / sqrt(reps)) plus slack, the
standard errors only outside their chi-square band (at least 0.5 to 2
times the spread), and a study that raises fails. Its lines start with
``SMOKE`` and are not coverage results. The rule in full is in
``surpyval/tests/calibration/README.md``. ``publish.yml`` needs every job
of the release run green, the smoke run included.

A study routes every replicate count through ``smoke_reps`` (and a
study's own assertions get a smoke check before them);
``surpyval/tests/test_calibration_smoke.py`` checks it and that without
the switch nothing changes. The studies run by hand in full
(``BY_HAND``) are in the smoke run too.
``python .github/calibration_plan.py since BASE HEAD`` lists the full
groups of the studies a change between two commits touches: run those
locally, in full, before the release: the weekly run measures them only
once they are on ``main``.

A study's code is its own file, the test modules it imports, the shared
code, and what it declares in ``MODULES`` near its top, a tuple of paths:
a directory ends in ``/``, a pattern has ``*``, any other is a file. A
new study declares the packages of the models it checks;
``surpyval/tests/test_calibration_plan.py`` fails when it declares
nothing, when a class or function it uses (or a base class of one) is
defined outside what it declares, and when one of its tests runs in no
group or in two, or in no smoke job or in two. A study not named in a group runs in ``rest``; one that
takes long gets a group of its own, with its measured time and limits
(``job_timeout`` about twice the group's time, ``test_timeout`` about
twice its longest test's). A calibration-marked test outside
``surpyval/tests/calibration`` is listed in the plan's ``ELSEWHERE`` with
its code. Which group a study runs in changes no result: every seed is
per study.

Documentation
-------------

The documentation executes its own code examples when it is built. Code in
``.. jupyter-execute::`` directives is run in a Jupyter kernel during the
Sphinx build, and the text output and matplotlib figures are embedded in the
rendered pages. This means the examples and images never go stale — they
always reflect the installed version of SurPyval — and an example that no
longer runs will fail the documentation build.

To build the documentation locally:

.. code-block:: bash

    pip install -e ".[docs]"
    sphinx-build -b html -W --keep-going docs docs/_build/html

``-W`` turns warnings into errors, which is how continuous integration and
Read the Docs both build. A Sphinx warning is rarely cosmetic -- a broken
cross-reference silently renders as plain text, a mistyped ``autoclass`` path
drops the class from the page entirely -- so the build is kept at zero
warnings rather than at "succeeded, N warnings". ``--keep-going`` reports all
of them instead of stopping at the first.

When writing documentation, prefer ``.. jupyter-execute::`` over static
``.. code-block:: python`` blocks with pasted outputs or screenshots. All
cells in a page share one kernel, so later cells can use variables defined
in earlier ones. Anything a cell writes to stderr fails the build, so cells
must run without warnings: fix the example (better data or arguments) rather
than hide a warning. Only when the warning is itself the point being taught,
add the ``:stderr:`` option so it is rendered in the page. Seed any
randomness, so the numbers quoted in the text are the numbers the build
prints.

Checking the numbers quoted in the text
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A cell's output is regenerated on every build, but a number quoted in the
prose around it ("a shape of about 2.1", "83 wear-out failures", "the lower
AIC") is not, and it goes stale silently when the output changes. So every
such claim is checked by a hidden cell after the paragraph that makes it:

.. code-block:: rst

    The shape :math:`\beta \approx 2.1` is greater than one, ...

    .. jupyter-execute::
        :hide-code:
        :hide-output:

        assert round(model.params[1], 1) == 2.1, model.params

The cell runs in the page's kernel like any other and renders nothing; a
failing ``assert`` stops the build with its traceback. Some conventions:

- Check the claim at the precision the text states it: ``round(x, 1) == 2.1``
  for "about 2.1", a comparison for "lower", "wider" or "inside the interval".
- Give the value as the assertion message, so a failure shows what the output
  now is.
- Prefix names used only by a check with ``_``, and never change a variable a
  later cell uses. If a claim needs a value that a visible cell computed but
  did not keep (inside a loop, say), keep it in that cell (``aic[df] = ...``)
  rather than repeating an expensive computation in the check.
- Inputs (the parameters a simulation was drawn from), definitions and
  literature values need no check.
- When a check fails because an output changed, correct the text to the new
  output rather than loosening the check.

To iterate on a page, rerun the build command above: Sphinx keeps its doctree
cache in ``docs/_build/html/.doctrees``, so after the first full build a
rebuild re-reads, and so re-executes, only the pages that changed.
