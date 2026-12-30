Saving and Loading Models
=========================

A fitted model can be saved and restored later, or in another process,
without refitting. Almost every fitted SurPyval model can be serialised
to a plain dictionary with ``to_dict()`` and written to JSON with
``to_json(path)``. The dictionaries hold only plain Python types, so they
can also go straight into a document store (the round trip through
BSON/MongoDB is tested). What a restored model keeps, and what needs the
original data, is described in :doc:`Conventions`.

Restoring takes one call whichever class wrote the file: the
package-level readers dispatch on the serialised dictionary itself.

.. code:: python

    import surpyval

    model = surpyval.Weibull.fit(x)
    model.to_json("weibull.json")

    restored = surpyval.from_json("weibull.json")  # any model's file
    restored = surpyval.from_dict(model_dict)      # any model's dict

The class-level readers on the fitted-model classes
(``Parametric.from_dict``, ``SemiParametricRegressionModel.from_dict``,
... and the matching ``from_json``) remain available when the model class
is known up front; each rejects a dictionary written by a different class
with a ``ValueError``. The readers belong to the *model* classes, not to
the fitters: ``Weibull.from_dict`` and ``CoxPH.from_dict`` do not exist.

``CompetingRisksProportionalHazards`` serialises the same way, for both
``model="Cox"`` and ``model="Fine-Gray"``; its per-cause optimiser results
(``results``) are not stored.

Some details differ between families:

- **Take it that a saved model holds the data it was fitted to**, and bear
  that in mind before you share its file. Many kinds need their data, or
  the times in them, to predict: every Bayesian fit, the non-parametric
  and semi-parametric models, the multi-state, panel and degradation
  models, and others. The rows, the times or the names of the groups are
  then in the file without being asked for, under keys of many names, not
  only ``data``. These kinds do not hold the rows: ``Parametric`` (unless
  saved with ``with_data=True``), ``ParametricRegressionModel``,
  ``DistributionalRegressionModel``, ``RoystonParmarModel``,
  ``MixtureModel``, ``MixtureCureModel``, ``PromotionTimeCureModel``,
  ``ZeroInflatedModel``, ``EquivalenceModel``, ``ServiceAgeingModel``,
  ``ExcessHazard``,
  ``ParametricCompetingRisks``, ``ParametricCompetingRisksRegression``,
  ``ParametricRecurrenceModel``, ``ProportionalIntensityModel``,
  ``CauseSpecificNHPP``, ``CauseSpecificProportionalIntensity``,
  ``RenewalModel``, ``RenewalRegressionModel``,
  ``JelinskiMorandaModel``, ``LittlewoodVerrallModel``,
  ``JointModel``, ``WienerProcessModel``, ``GammaProcessModel`` and
  ``InducedFailureDistribution``. Even these can give single values away:
  the number of units, or the first failure (an offset fit's
  ``offset_bound``, a ``Uniform``'s parameters).
- Only the univariate ``Parametric`` and ``NonParametric`` models take
  ``to_dict(with_data=True)``, which stores the fitted data as well so
  that ``plot`` and likelihood-ratio bounds (parametric) or
  ``cb(method='bootstrap')`` (non-parametric) work after restoring;
  ``to_json(path, with_data=True)`` writes the same to a file (any
  other model's ``to_json`` refuses ``with_data=True`` with a
  ``TypeError``). The information criteria need no data: a fitted
  univariate or regression model stores their sample size (``"ic_n"``),
  so ``bic`` and ``aic_c`` work on the restored model either way.
- Files saved by SurPyval 0.34 or earlier load and predict as they did,
  but four things they do not hold cannot be put back: a frailty model's
  ``group_labels`` that were numbers are text (``'3'``, not ``3``), a
  zero-inflated regression's ``fit_route`` is ``None``, the upper end of
  an offset's entry in ``bounds`` is ``None`` (unless the file holds the
  data), and a ``BayesianCompetingRisks`` whose causes were fitted together
  has no joint fit (``result`` is ``None``, so no ``waic``, ``loo`` or
  ``diagnostics``). Fit the model again and save it to have them.
- The degenerate ``NeverOccurs`` and ``InstantlyOccurs`` distributions
  have no fitted state: the class itself is the model, so ``to_dict``,
  ``to_json``, ``from_dict`` and ``from_json`` are called on the class
  (``NeverOccurs.to_json(path)``), and ``surpyval.from_json`` returns the
  class.
- Every reader -- the package-level ones and each class's own
  ``from_dict`` / ``from_json`` alike -- checks the ``"schema"`` (an
  integer no newer than this SurPyval), names the entry a truncated or
  hand-edited dictionary is missing, and refuses the parameters of a
  univariate parametric model that fall outside the distribution's
  bounds, each with a ``ValueError``.
- These cannot be saved and raise an error from ``to_dict``: an
  accelerated-life model with a user-defined
  life model, and a copula of a custom family. A regression fitted with
  a formula is saved with its levels and fitted transform statistics
  (``C(...)``, ``scale()``, ``poly()``, splines); a formula whose state
  cannot be stored as JSON raises at ``to_dict`` instead.
- A model of a ``Discretize(...)`` or ``PromotionTime(...)`` distribution is read back like any
  other. A model of a ``CustomDistribution`` stores the distribution's
  name only (its cumulative hazard is a Python function):
  ``from_dict`` reads it back in a session that has constructed the same
  ``CustomDistribution`` again, and otherwise raises a ``ValueError``
  saying so.

Infinite and NaN values
-----------------------

A fitted model holds values that are not finite numbers: an untruncated
bound (``-inf``, ``inf``), a cumulative hazard after the last death
(``inf``), an undefined variance (``nan``). JSON cannot write them --
Python's ``json`` writes the non-standard ``Infinity`` and ``NaN``, which
strict parsers (JavaScript's ``JSON.parse``, many databases) refuse -- so
the dictionaries use a convention of their own, and are strict JSON:

- each non-finite value is written as ``null``;
- the dictionary holding it records what every such ``null`` stood for
  under ``"non_finite"``: for each kind present (``"inf"``, ``"-inf"``,
  ``"nan"``) a list of `JSON Pointers
  <https://www.rfc-editor.org/rfc/rfc6901>`_ to the values, relative to
  that dictionary. A model dictionary nested in another (a copula's
  margins, a tree's leaves) carries its own record. A ``null`` that no
  record names is an ordinary missing value.

.. code:: python

    >>> surpyval.KaplanMeier.fit([3, 4, 5]).to_dict()
    {..., 'H': [0.405..., 1.098..., None],
     'greenwood': [0.166..., 0.666..., None],
     'non_finite': {'inf': ['/H/2'], 'nan': ['/greenwood/2']}, 'schema': 2}

Every reader restores the original values, so a round trip is exact. A
consumer in another language sees ``null`` where no number applies, and
can use the record to recover the values. Dictionaries and files written
before this convention (``"schema"`` 0 or 1, holding ``Infinity`` or
``NaN``, which Python's ``json`` reads) still load.

Each file is stamped with the *oldest* schema version that reads it
correctly (:func:`~surpyval.serialisation.required_schema`). A file with no
non-finite value -- most fitted parametric, regression, recurrent, copula
and degradation models -- has exactly the schema-1 layout and is stamped
``1``, so SurPyval 0.20, which reads schema 1, still loads it (the test suite
checks this against that release). A file that records non-finite values as
``null``, as most non-parametric models and anything saved with
``with_data=True`` do, is stamped ``2``; an older SurPyval refuses it with an
error asking for an upgrade rather than misreading its ``null`` values. So is
a regression model fitted with a formula that SurPyval 0.20 cannot rebuild
(a wrapped categorical such as ``C(g)``, integer category levels, or a
fitted transform such as ``scale(z)``); a formula of plain columns and
string categoricals is stamped ``1``. So is a regression model fitted with
``center=True`` (``CoxPH``, ``FineGray``,
``CompetingRisksProportionalHazards`` or a parametric regression) whose
covariate means ``center`` are not all zero: its baseline is that of a unit
at ``center``, which SurPyval 0.20 would ignore, reading the baseline as at
``Z = 0``. A model with its baseline at ``Z = 0``, the default, has no
``center`` and the layout of before. ``SurpyvalData.to_json`` uses the same
convention. :func:`~surpyval.serialisation.encode_non_finite` and
:func:`~surpyval.serialisation.decode_non_finite` apply and undo it on
any dictionary.

The later versions, each refused by the SurPyval releases before it:

.. list-table::
   :header-rows: 1

   * - Schema
     - Stamped on
     - First read by
   * - 3
     - ``SurpyvalData`` with sampling weights ``w``: a reader without
       weights would drop them. (Weighted models were schema 3 in 0.26.)
     - 0.26
   * - 4
     - A model fitted with weights ``w`` (``"weighted": true``), whose
       ``"hess_inv"`` is the inverse Hessian and ``"covariance"`` the
       robust covariance (0.26 wrote the robust covariance as
       ``"hess_inv"``); a stratified Cox model (``"strata"``); a model
       whose coefficients carry their signs (``"coefficient_signs"``).
     - 0.27
   * - 5
     - A joint model with the accelerated survival part
       (``"survival": "AFT"``, from ``JointAFT``): a reader without it
       would predict from it as a proportional hazards model.
     - 0.29
   * - 6
     - A joint or degradation model on a spline path (``"path_model"``
       a dictionary of its knots, not a name).
     - 0.30
   * - 7
     - A panel multi-state model with misclassified states
       (``"misclassification"``): a reader without it has no place for
       the probabilities.
     - 0.33
   * - 8
     - A Bayesian Cox fit with Efron's ties on data with tied failures
       (its ``"target"``'s ``"efron_steps": true``): a reader without
       them would take Breslow's ties.

       A panel multi-state model with covariates on its misclassification
       or initial probabilities (``"misclassification_covariates"``,
       ``"initial_covariates"``): a reader without it would take the
       coefficients for initial probabilities.

       A parametric regression on a discrete baseline
       (``"counts_likelihood": true``), fitted by the probability of each
       count. One without the entry was saved by 0.34 or before, whose
       estimates on a discrete baseline are wrong, and is refused.

       A ``DiscreteTimeRegression`` fitted by ``fit_tvc``
       (``"tvc_subject_ids"``), a ``ParametricCompetingRisksRegression``
       fitted to left- or interval-censored rows (``"joint"``), a shared
       frailty model fitted with delayed entry (``"entry_selects"``) and a
       regression fitted with a group penalty (``"penalty"`` with
       ``"groups"``): a reader without them would drop the entry.

       A ``CoxAalen`` model whose multiplicative covariates are so far from
       0 that no float holds its curves there (``"middle_only": true``): a
       reader without it would take them for 0.
     - 0.36

.. _saved-model-dictionary:

The saved-model dictionary
--------------------------

Code outside SurPyval (a web service, a database query, a program in
another language) can read the dictionary ``to_dict`` writes without
loading the model. Its layout is a contract, set out here key by key:

- Every dictionary written by an earlier release keeps loading, whatever
  its ``"schema"``.
- From 1.0, a 1.x release may **add** keys, but never renames or removes
  one, nor changes what an existing key holds. A reader should therefore
  ignore keys it does not know. (See :doc:`Deprecation Policy`.)
- A key listed as written "when it applies" is left out, not written as
  ``null``, when it does not apply.

The tables below were made by fitting one model of every class the
readers know and listing its keys; ``surpyval/tests/test_json_serialisation.py``
checks them against the code, so they cannot drift.

Keys in every dictionary
~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - What it holds
   * - ``schema``
     - The oldest layout version that reads the dictionary correctly, an
       integer (see above).
   * - ``model`` or ``parameterization``
     - Which class wrote it, so that :func:`~surpyval.serialisation.from_dict`
       can choose the reader. Most classes write ``"model"``, set to the
       class name. Six write ``"parameterization"`` instead:
       ``"parametric"`` (``Parametric``), ``"non-parametric"``
       (``NonParametric``, whose ``"model"`` holds the estimator,
       ``"Kaplan-Meier"`` for example), ``"parametric-regression"``
       (``ParametricRegressionModel``), ``"copula"``
       (``CopulaModel``), ``"copula-regression"``
       (``CopulaRegressionModel``) and ``"bivariate-non-parametric"``
       (``BivariateNonParametric``). A few classes write both; ``"model"`` then
       decides.

.. _saved-model-optional-keys:

Keys any model writes when they apply
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - When, and what it holds
   * - ``non_finite``
     - The dictionary holds a value that is not a finite number: where
       each ``null`` came from (see `Infinite and NaN values`_).
   * - ``unit``
     - The model has a unit (``unit=`` on ``fit``): its text.
   * - ``weighted``
     - The model was fitted with sampling weights ``w``: ``true``.
   * - ``effective_n``
     - With ``weighted``: the effective sample size.
   * - ``too_few_units``
     - A weighted ``Parametric`` with too few units for a covariance: how many
       different units there are, how many parameters were estimated, and how
       many of these the units tell of. A reader without the key refuses the
       standard errors too, for another reason.
   * - ``untold``
     - A weighted parametric regression with a unit alone in its group: the
       directions of the parameters that no unit tells of (``ways``, a row a
       parameter) and the inverse information (``bread``), of the reported
       parameters and (``inner_ways``, ``inner_bread``) of those the bounds
       are computed in. ``covariance`` is then the whole one, and what rests
       on a direction is ``nan`` when it is asked for. A reader without the
       key gives that group's standard error, which is far too small.
   * - ``data``
     - ``to_dict(with_data=True)`` (``Parametric`` and ``NonParametric``):
       the fitted data, ``x``, ``c``, ``n``, ``t`` (and ``w``). Some
       models that need their data to predict always store it under this
       key (listed below).
   * - ``feature_names``
     - A regression model whose covariates have names: the names, in
       the order of the coefficients.
   * - ``formula``
     - A regression model fitted with a formula: its text.
   * - ``formula_meta``
     - With ``formula``: the levels and fitted transform statistics
       needed to build the same design matrix again.
   * - ``center``
     - A regression model fitted with ``center=True``: the covariate
       values its baseline is at.
   * - ``maximum_gap``
     - A ``"verified"`` fit, whose ceiling was worked out: the most its
       log-likelihood can be below the highest there is, at most 0.000001
       (0 for an exact formula; times the mean weight, for a fit with
       weights ``w``). Without it, a ``maximum`` of
       ``"verified"`` is read as ``"not proven"``: SurPyval 0.35 and
       earlier wrote ``"verified"`` for every fit that passed the checks
       made at it. They ignore the key.
   * - ``held_at``
     - An additive hazards fit on the boundary of its support, where its
       hazard is 0: the time of the observation that holds it there. Its
       standard errors are approximate. SurPyval 0.35 and earlier ignore
       it.
   * - ``maximum_exists``
     - A fit that is not ``"verified"``, where it is shown that
       there is one (``true``) or that there is none (``false``):
       ``model.maximum_exists``. Not written where another key says it
       (``maximum``, ``no_highest_point``). SurPyval 0.35 and earlier ignore
       it.
   * - ``maximum_exists_why``
     - With ``maximum_exists``, the reason in words.
   * - ``stopped_short``
     - An ``"unverified"`` fit that ended at a limit of its family though
       there is shown to be a best answer: ``"unbeaten"`` where no other start
       that was tried ended higher, else ``"short"``. Its Wald bounds
       are ``nan``. SurPyval 0.36 and earlier ignore it and give them.
   * - ``maximum_check``
     - A fit by another measure than a likelihood, shown to be the best when
       it was made: what ``model.maximum_check()`` returns, as a dictionary, without
       the measure. Better parameters are not kept: ``params`` says so.
   * - ``optima``
     - A ``Parametric`` fit or a parametric regression of whose optima
       something is known: their
       ``number``, its own included (``model.solution.n_optima``); ``how``
       that is known (``"exactly"``, ``"at most"`` or ``"at least"``); and the
       ``theorem``, where it is proven. Not written where the data are saved
       too and the rows say it again, nor for a regression before it was asked
       for: ``model.solution`` works it out from the data, which a saved
       regression has not. For parameters that were changed after
       the fit ``number`` is ``null`` and ``how`` is ``"changed"``: nothing is
       then said of their optima. ``fit_at_none`` is ``true`` where a count
       showed that the fit is at none of them.
       SurPyval 0.36 and earlier ignore it.
   * - ``other_peaks``
     - A ``Parametric`` fit or a parametric regression whose search found more
       optima than its own: a list with the ``params`` of each, in the order
       of the model's, its ``gamma`` where the fit has an offset, and how far its
       log-likelihood is ``below`` that of the fit. Not written where there are none, nor for parameters that were
       changed after the fit. SurPyval 0.36 and earlier ignore it.
   * - ``no_highest_point``
     - A fit with an offset, a mixture, or a ``ChangePoint`` fit that
       estimated ``tau``, whose ``maximum`` is ``"local maximum"`` because
       its likelihood has no highest point: ``true``. Without it a ``"local maximum"`` is read as a fit that a
       simpler model fits better than, and its likelihood-ratio bounds warn
       so. SurPyval 0.35 ignores the key and reads every such file that way;
       the estimates and bounds are the same.

Names shared between families
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Where a key below appears, it means the same thing whichever model wrote
it:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Key
     - What it holds
   * - ``params``
     - The fitted parameters (or coefficients), a list of numbers.
   * - ``param_names``
     - The names of ``params``, in the same order.
   * - ``covariance``
     - The parameters' covariance matrix (with weights, the robust one).
   * - ``hess_inv``
     - The inverse Hessian of the negative log-likelihood. Without
       weights it equals ``covariance``.
   * - ``_neg_ll``
     - The fitted negative log-likelihood.
   * - ``ic_n``
     - The sample size used by ``bic`` and ``aic_c``.
   * - ``maximum``
     - Whether the fit reached a maximum of the likelihood: ``"verified"``
       (the most that any others can be better by was worked out),
       ``"not proven"`` (it passed the checks made at the fit),
       ``"local maximum"`` (an additive hazards fit, a fit with an offset,
       a mixture or a change point at an estimated time whose likelihood has
       no highest point, or a distribution, an ``ExpoWeibull`` say, that a
       limit of its family fits better than),
       ``"unverified"``, ``"no finite maximum"`` or
       ``"not applicable"``. SurPyval 0.34 and earlier refuse a dictionary
       that says ``"local maximum"``, and 0.35 and earlier one that says
       ``"not proven"``.
   * - ``data_summary``
     - The "Data" line of the model's printout.
   * - ``found``
     - How the fit was found: its ``optimizer`` and, by another method than
       maximum likelihood, whether the search ``settled`` and the
       ``mismatch`` that a fit by moments left; and ``users_class`` where a
       class of your own made the fit. ``maximum_check()`` of a model read
       back needs it to say what it said of the fit.
   * - ``distribution`` or ``dist``
     - The name of the distribution (``"Weibull"``).
   * - ``how``
     - The fitting method (``"MLE"``, ``"MPP"``, ...).
   * - ``kind``
     - The model's family within its class (``"Cox"``, ``"PH"``, ...).
   * - ``x``
     - The times at which a step-function estimate is stored.

Keys of each class
~~~~~~~~~~~~~~~~~~

"Always" lists the keys every fitted model of that class writes, besides
``schema`` and the identifying key; "When it applies" lists the keys
written only by some fits (a Turnbull estimate, a stratified or
delayed-entry Cox model, a parametric model with fixed parameters, and
so on) beyond those in `Keys any model writes when they apply`_. A model
nested inside another (a competing-risks model's per-cause models, a
forest's trees, a copula's margins) is a dictionary of its own class,
with its own ``schema``.

.. list-table::
   :header-rows: 1
   :widths: 22 22 36 20

   * - Class
     - Identified by
     - Always
     - When it applies
   * - ``Parametric``
     - ``"parameterization": "parametric"``
     - ``distribution``, ``how``, ``param_names``, ``params``, ``lfp``, ``p``, ``zi``, ``f0``, ``offset``, ``gamma``, ``hess_inv``, ``covariance``, ``_neg_ll``, ``maximum``, ``data_summary``, ``ic_n``, ``found``
     - ``fixed``, ``custom``, ``event_counts``, ``n_trials``, ``hr`` (a hazard ratio other than 1; schema 5), ``offset_bound`` (an offset fit: the largest ``gamma`` its data allow)
   * - ``NonParametric``
     - ``"parameterization": "non-parametric"``
     - ``x``, ``r``, ``d``, ``R``, ``F``, ``H``, ``greenwood``, ``data_summary``
     - ``estimator``, ``tol``, ``max_iter``, ``algorithm``, ``support``, ``band_n``, ``interval_or_left_units``, ``right_truncated_units``, ``maximum`` (a Kaplan-Meier or a Turnbull estimate)
   * - ``ParametricRegressionModel``
     - ``"parameterization": "parametric-regression"``
     - ``kind``, ``distribution``, ``phi_param_map``, ``params``, ``k``, ``k_dist``, ``fixed``, ``gamma``, ``p``, ``f0``, ``covariance``, ``_neg_ll``, ``maximum``, ``ic_n``, ``data_summary``
     - ``reg_model_name``, ``inference_centring``, ``life_model_name``, ``counts_likelihood``
   * - ``DistributionalRegressionModel``
     - ``"model": "DistributionalRegressionModel"``
     - ``kind``, ``distribution``, ``links``, ``coefficient_signs``, ``covariate_positions``, ``width``, ``phi_param_map``, ``params``, ``aliased_coefficients``, ``k``, ``k_dist``, ``fixed``, ``covariance``, ``inference_centring``, ``_neg_ll``, ``maximum``, ``ic_n``, ``data_summary``
     - --
   * - ``MixtureCureModel``
     - ``"model": "MixtureCureModel"``
     - ``kind``, ``distribution``, ``links``, ``coefficient_signs``, ``covariate_positions``, ``width``, ``phi_param_map``, ``params``, ``aliased_coefficients``, ``k``, ``k_dist``, ``fixed``, ``covariance``, ``inference_centring``, ``_neg_ll``, ``maximum``, ``ic_n``, ``data_summary``, ``latency``
     - --
   * - ``PromotionTimeCureModel``
     - ``"model": "PromotionTimeCureModel"``
     - ``kind``, ``distribution``, ``links``, ``coefficient_signs``, ``covariate_positions``, ``width``, ``phi_param_map``, ``params``, ``aliased_coefficients``, ``k``, ``k_dist``, ``fixed``, ``covariance``, ``inference_centring``, ``_neg_ll``, ``maximum``, ``ic_n``, ``data_summary``, ``latency``
     - --
   * - ``ZeroInflatedModel``
     - ``"model": "ZeroInflatedModel"``
     - ``kind``, ``distribution``, ``links``, ``coefficient_signs``, ``covariate_positions``, ``width``, ``phi_param_map``, ``params``, ``aliased_coefficients``, ``k``, ``k_dist``, ``fixed``, ``covariance``, ``inference_centring``, ``_neg_ll``, ``maximum``, ``ic_n``, ``data_summary``, ``latency``
     - ``fit_route`` (``"two-stage"`` or ``"joint"``)
   * - ``SemiParametricRegressionModel``
     - ``"model": "SemiParametricRegressionModel"``
     - ``kind``, ``beta``, ``params``, ``x``, ``r``, ``d``, ``h0``, ``H0``, ``tie_method``, ``baseline_method``, ``is_tvc``, ``p_values``, ``se``, ``covariance``, ``_neg_ll``, ``ic_n``, ``maximum``, ``data_summary``
     - ``tl``, ``strata``, ``firth``
   * - ``CaseCohortModel``
     - ``"model": "CaseCohortModel"``
     - ``kind``, ``beta``, ``params``, ``x``, ``r``, ``d``, ``h0``, ``H0``, ``tie_method``, ``baseline_method``, ``is_tvc``, ``p_values``, ``se``, ``covariance``, ``maximum``, ``data_summary``, ``design``, ``curve_variance``
     - ``tl``
   * - ``NestedCaseControlModel``
     - ``"model": "NestedCaseControlModel"``
     - ``kind``, ``beta``, ``params``, ``x``, ``r``, ``d``, ``h0``, ``H0``, ``tie_method``, ``baseline_method``, ``is_tvc``, ``p_values``, ``se``, ``covariance``, ``_neg_ll``, ``ic_n``, ``maximum``, ``data_summary``, ``design``
     - ``curve_variance`` (with ``x=`` and ``at_risk=``)
   * - ``FrailtyModel``
     - ``"model": "FrailtyModel"``
     - ``kind``, ``family``, ``distribution``, ``dist_params``, ``beta``, ``theta``, ``k_dist``, ``param_names``, ``group_labels``, ``frailties``, ``n_obs``, ``n_events``, ``n_groups``, ``n_events_weighted``, ``n_obs_weighted``, ``_neg_ll``, ``maximum``, ``covariance``
     - ``entry_selects`` (with delayed entry, schema 8)
   * - ``CoxFrailtyModel``
     - ``"model": "CoxFrailtyModel"``
     - ``kind``, ``family``, ``tie_method``, ``beta``, ``theta``, ``center``, ``x``, ``h0``, ``H0``, ``parameter_names``, ``group_labels``, ``frailties``, ``n_obs``, ``n_events``, ``n_groups``, ``_neg_ll``, ``log_likelihood_no_frailty``, ``k``, ``n_events_weighted``, ``n_obs_weighted``, ``data_summary``, ``maximum``, ``covariance``
     - --
   * - ``CoxMixedEffectsModel``
     - ``"model": "CoxMixedEffectsModel"``
     - ``kind``, ``tie_method``, ``beta``, ``center``, ``parameter_names``, ``strata``, ``baselines``, ``terms``, ``_neg_ll``, ``log_likelihood_penalised``, ``log_likelihood_fitted``, ``log_likelihood_null``, ``log_likelihood_no_random``, ``df_penalised``, ``fixed_variance``, ``k``, ``n_obs``, ``n_events``, ``n_events_weighted``, ``n_obs_weighted``, ``data_summary``, ``maximum``, ``covariance``
     - --
   * - ``AdditiveHazardsModel``
     - ``"model": "AdditiveHazardsModel"``
     - ``beta``, ``params``, ``x``, ``h0``, ``H0``, ``covariance``, ``se``, ``p_values``, ``drift``
     - --
   * - ``AalenAdditiveModel``
     - ``"model": "AalenAdditiveModel"``
     - ``x``, ``B``, ``B_var``, ``B_cov``, ``n_terms``, ``penalizer``, ``aliased``, ``stopped_at``
     - ``middle``, ``B_middle``, ``B_cov_middle`` (a covariate more than ten times its range from 0: the covariates' medians, 0 for the others, and ``B`` and its covariance on the covariates less these, which predictions use)
   * - ``BuckleyJamesModel``
     - ``"model": "BuckleyJamesModel"``
     - ``beta``, ``resid``, ``resid_surv``, ``n_iter``, ``converged``, ``data``
     - --
   * - ``CoxAalenModel``
     - ``"model": "CoxAalenModel"``
     - ``x``, ``A``, ``A_cov``, ``A_beta_cov``, ``beta``, ``covariance``, ``robust_covariance``, ``additive``, ``multiplicative``, ``aliased``, ``n_iter``, ``converged``, ``stopped_at``
     - ``middle``, ``A_middle``, ``A_cov_middle``, ``A_beta_cov_middle`` (the same, for a unit at the medians), ``middle_only`` (schema 8: ``A`` and its covariances, those of a unit at 0, are nan, as no float holds them)
   * - ``RankAFTModel``
     - ``"model": "RankAFTModel"``
     - ``beta``, ``covariance``, ``smoothing``, ``resid``, ``resid_surv``, ``rank_weights``, ``n_iter``, ``converged``, ``data``
     - --
   * - ``QuantileRegressionModel``
     - ``"model": "QuantileRegressionModel"``
     - ``method``, ``step``, ``taus``, ``intercepts``, ``coefs``, ``data``
     - --
   * - ``ProportionalOddsModel``
     - ``"model": "ProportionalOddsModel"``
     - ``beta``, ``params``, ``se``, ``covariance``, ``p_values``, ``x``, ``d``, ``g0``, ``G0``, ``_neg_ll``, ``ic_n``, ``n_iter``, ``maximum``, ``data_summary``
     - --
   * - ``IntervalCoxPHModel``
     - ``"model": "IntervalCoxPHModel"``
     - ``beta``, ``params``, ``se``, ``covariance``, ``p_values``, ``x``, ``H0``, ``H0_infinite``, ``intervals``, ``p0``, ``_neg_ll``, ``ic_n``, ``n_iter``, ``maximum``, ``data_summary``
     - --
   * - ``CoxNPMLEModel``
     - ``"model": "CoxNPMLEModel"``
     - ``estimator``, ``causes``, ``single``, ``betas``, ``se``, ``covariance``, ``p_values``, ``d``, ``left``, ``right``, ``allowed``, ``report_lower``, ``tau``, ``last_age``, ``center``, ``_neg_ll``, ``ic_n``, ``n_iter``, ``tol``, ``maximum``
     - --
   * - ``MixtureModel``
     - ``"model": "MixtureModel"``
     - ``dist``, ``m``, ``params``, ``w``, ``maximum``, ``_neg_ll``, ``ic_n``, ``theta_covariance``
     - ``custom``
   * - ``RoystonParmarModel``
     - ``"model": "RoystonParmarModel"``
     - ``scale``, ``knots``, ``params``, ``n``, ``n_events``, ``_neg_ll``, ``maximum``, ``ic_n``, ``covariance``
     - --
   * - ``FineGrayModel``
     - ``"model": "FineGrayModel"``
     - ``cause``, ``beta``, ``p_values``, ``baseline_times``, ``baseline_cumhaz``, ``_neg_ll``, ``maximum``, ``covariance``, ``se``, ``model_covariance``, ``ic_n``
     - --
   * - ``CompetingRisksProportionalHazards``
     - ``"model": "CompetingRisksProportionalHazards"``
     - ``how``, ``event_idx_map``, ``n_event_types``, ``x``, ``betas``, ``h0_e``, ``maximum``, ``_neg_ll``, ``ic_n``, ``covariances``
     - ``fg_models``
   * - ``ParametricCompetingRisks``
     - ``"model": "ParametricCompetingRisks"``
     - ``causes``, ``models``
     - ``joint``
   * - ``ParametricCompetingRisksRegression``
     - ``"model": "ParametricCompetingRisksRegression"``
     - ``causes``, ``models``
     - ``joint``
   * - ``ParametricMultiState``
     - ``"model": "ParametricMultiState"``
     - ``transitions``, ``x``, ``tl``, ``state``, ``e``, ``n``, ``i``, ``clock``, ``models``
     - ``joint`` (a joint fit), ``tr``, ``reached`` (right truncation)
   * - ``ParametricMultiStateRegression``
     - ``"model": "ParametricMultiStateRegression"``
     - ``transitions``, ``x``, ``tl``, ``state``, ``e``, ``n``, ``i``, ``clock``, ``models``, ``Z``, ``covariate_names``
     - ``joint`` (a joint fit), ``tr``, ``reached`` (right truncation)
   * - ``PanelMultiState``
     - ``"model": "PanelMultiState"``
     - ``transitions``, ``x``, ``s``, ``i``, ``obstype``, ``Z``, ``censored``, ``exact_entry``, ``pci``, ``covariate_names``, ``shared``, ``theta``, ``cov_theta``, ``_neg_ll``, ``n_obs``, ``scale``, ``mean``, ``sd``, ``kept``
     - ``maximum``, ``misclassification``, ``initial_probabilities``, ``initial_estimated`` (misclassified states), ``_at_edge`` (parameters at an end of their range), ``information_finite`` (a fit with no covariance)
   * - ``PanelMultiStateRegression``
     - ``"model": "PanelMultiStateRegression"``
     - ``transitions``, ``x``, ``s``, ``i``, ``obstype``, ``Z``, ``censored``, ``exact_entry``, ``pci``, ``covariate_names``, ``shared``, ``theta``, ``cov_theta``, ``_neg_ll``, ``n_obs``, ``scale``, ``mean``, ``sd``, ``kept``
     - ``maximum``, ``misclassification``, ``initial_probabilities``, ``initial_estimated`` (misclassified states), ``misclassification_covariates``, ``initial_covariates`` (covariates on their probabilities), ``intensity_covariates`` (the columns that act on the intensities, where not all do), ``_at_edge`` (parameters at an end of their range), ``information_finite`` (a fit with no covariance)
   * - ``ParametricPanelMultiState``
     - ``"model": "ParametricPanelMultiState"``
     - ``transitions``, ``x``, ``s``, ``i``, ``obstype``, ``censored``, ``censored_codes``, ``exact_entry``, ``clock``, ``models``, ``joint``, ``max_moves``, ``truncation_tol``, ``truncation_error``, ``omitted``
     - --
   * - ``ParametricPanelMultiStateRegression``
     - ``"model": "ParametricPanelMultiStateRegression"``
     - ``transitions``, ``x``, ``s``, ``i``, ``obstype``, ``censored``, ``censored_codes``, ``exact_entry``, ``Z``, ``covariate_names``, ``clock``, ``models``, ``joint``, ``max_moves``, ``truncation_tol``, ``truncation_error``, ``omitted``, ``coarsened``
     - --
   * - ``CompetingRisks``
     - ``"model": "CompetingRisks"``
     - ``event_idx_map``, ``n_event_types``
     - the Aalen-Johansen estimate: ``method``, ``x``, ``d``, ``r``, ``h0``, ``H0``, ``S``, ``d_e``, ``h0_e``, ``H0_e``, ``IIF``, ``CIF``, and ``support``; ``maximum`` (either estimate); the NPMLE of interval-censored rows, marked ``estimator`` (``"NPMLE"``; absent for Aalen-Johansen): ``beyond``, ``_neg_ll``, ``converged``, ``gap``, ``iterations``, ``tol``, ``max_iter``, ``atom_cause``, ``atom_lower``, ``atom_upper``, ``atom_mass``, ``data_xl``, ``data_xr``, ``data_cause``, ``data_n``
   * - ``MultiState``
     - ``"model": "MultiState"``
     - ``transitions``, ``x``, ``tl``, ``state``, ``e``, ``n``, ``i``
     - --
   * - ``MultiStateProportionalHazards``
     - ``"model": "MultiStateProportionalHazards"``
     - ``transitions``, ``x``, ``tl``, ``state``, ``e``, ``n``, ``i``, ``Z``, ``covariate_names``, ``shared``, ``tie_method``
     - ``shared_groups``, ``baseline_groups``
   * - ``LandmarkCox``
     - ``"model": "LandmarkCox"``
     - ``life``, ``at``, ``horizon``, ``baseline``, ``degree``, ``varying``, ``tie_method``
     - --
   * - ``CauseSpecificMCF``
     - ``"model": "CauseSpecificMCF"``
     - ``event_types``, ``models``
     - ``support``
   * - ``CauseSpecificNHPP``
     - ``"model": "CauseSpecificNHPP"``
     - ``dist``, ``event_types``, ``models``, ``covariances``, ``end``
     - --
   * - ``CauseSpecificProportionalIntensity``
     - ``"model": "CauseSpecificProportionalIntensity"``
     - ``baseline``, ``event_types``, ``models``, ``covariances``
     - ``feature_names``
   * - ``CauseSpecificFrailty``
     - ``"model": "CauseSpecificFrailty"``
     - ``event_types``, ``baselines``, ``params``, ``held``, ``n_covariates``, ``covariance``, ``item_ids``, ``item_events``, ``item_exposure``, ``maximum``
     - ``feature_names``
   * - ``CauseSpecificAndersenGill``
     - ``"model": "CauseSpecificAndersenGill"``
     - ``event_types``, ``models``, ``joint_covariance``
     - --
   * - ``CauseSpecificPanelCountMCF``
     - ``"model": "CauseSpecificPanelCountMCF"``
     - ``how``, ``event_types``, ``x``, ``i``, ``n`` (one list per cause), ``cause_maximum`` (whether each cause's fit is the maximum, and how far it can be below it)
     - --
   * - ``CauseSpecificPanelCountRegression``
     - ``"model": "CauseSpecificPanelCountRegression"``
     - ``how``, ``event_types``, ``x``, ``i``, ``n`` (one list per cause), ``Z``, ``params``, ``cause_maximum`` (whether each cause's fit is the maximum, and how far it can be below it)
     - ``feature_names``
   * - ``DiscreteGrowthModel``
     - ``"model": "DiscreteGrowthModel"``
     - ``growth_model``, ``params``, ``method``, ``data``, ``cov``, ``maximum``
     - --
   * - ``BinomialRegressionModel``
     - ``"model": "BinomialRegressionModel"``
     - ``link``, ``params``, ``parameter_names``, ``failures``, ``demands``, ``Z``
     - ``firth`` (``true`` for a fit by Firth's penalised likelihood, schema 8)
   * - ``DiscreteTimeRegressionModel``
     - ``"model": "DiscreteTimeRegressionModel"``
     - ``link``, ``baseline``, ``params``, ``parameter_names``, ``x``, ``c``, ``n``, ``tl``, ``Z``, ``columns``
     - ``feature_names``, ``tvc_subject_ids`` (the unit of each row of a ``fit_tvc``, schema 8)
   * - ``CompetingRisksFrailty``
     - ``"model": "CompetingRisksFrailty"``
     - ``causes``, ``distributions``, ``params``, ``parameter_names``, ``n_covariates``, ``group_labels``, ``frailties``, ``n_groups``, ``n_obs``, ``n_events``, ``k``, ``maximum``
     - ``_neg_ll``, ``ic_n``, ``covariance``, ``entry_selects``, ``feature_names``, ``formula``
   * - ``DiscreteTimeCompetingRisksModel``
     - ``"model": "DiscreteTimeCompetingRisksModel"``
     - ``link``, ``baseline``, ``causes``, ``params``, ``parameter_names``, ``x``, ``cause`` (its number in ``causes``, -1 for a censored row), ``n``, ``tl``, ``Z``, ``columns``
     - ``feature_names``, ``tvc_subject_ids`` (the unit of each row of a ``fit_tvc``, schema 8)
   * - ``DiscreteTimeMultiState``
     - ``"model": "DiscreteTimeMultiState"``
     - ``transitions``, ``link``, ``baseline``, ``clock``, ``params``, ``parameter_names``, ``covariate_names``, ``x``, ``tl``, ``state``, ``e`` (their numbers in the states, -1 for a censored row), ``n``, ``Z``
     - ``i`` (the unit of each row), ``carry_on``
   * - ``NonParametricCounting``
     - ``"model": "NonParametricCounting"``
     - ``x``, ``mcf_hat``, ``var``, ``origin``
     - ``support``, ``var_jackknife``, ``df_jackknife`` and ``n_items`` (the default interval's, since 0.36), ``lone_from`` (the first event with one item alone at risk, from which the bounds are NaN)
   * - ``TerminalMCF``
     - ``"model": "TerminalMCF"``
     - ``x``, ``mcf_hat``, ``var``, ``origin``, ``terminal_survival``
     - ``support``, ``lone_from`` (as ``NonParametricCounting``'s)
   * - ``PanelCountMCF``
     - ``"model": "PanelCountMCF"``
     - ``how``, ``x``, ``i``, ``n``, ``maximum``
     - --
   * - ``PanelCountRegression``
     - ``"model": "PanelCountRegression"``
     - ``how``, ``x``, ``i``, ``n``, ``Z``, ``params``, ``maximum``
     - --
   * - ``RelativeSurvival``
     - ``"model": "RelativeSurvival"``
     - ``method``, ``x``, ``at_risk``, ``events``, ``n_units``, ``observed``, ``expected``, ``variance``
     - --
   * - ``ExcessHazard``
     - ``"model": "ExcessHazard"``
     - ``params``, ``parameter_names``, ``breaks``, ``aliased``, ``k``, ``_neg_ll``, ``ic_n``, ``covariance``, ``rate_table``, ``maximum``
     - --
   * - ``RateTable``
     - ``"model": "RateTable"``
     - ``ages``, ``years``, ``strata``, ``rates``
     - --
   * - ``ParametricRecurrenceModel``
     - ``"model": "ParametricRecurrenceModel"``
     - ``dist``, ``params``, ``how``, ``covariance``, ``maximum``
     - ``clock``
   * - ``SharedFrailtyModel``
     - ``"model": "SharedFrailtyModel"``
     - ``baseline``, ``family``, ``how``, ``params``, ``n_covariates``, ``regression``, ``held``, ``covariance``, ``cluster_ids``, ``cluster_events``, ``cluster_exposure``, ``maximum``
     - ``feature_names``
   * - ``GhoshLinModel``
     - ``"model": "GhoshLinModel"``
     - ``beta``, ``center``, ``x``, ``mcf0``, ``covariance``, ``maximum``, ``n_units``, ``n_events``, ``n_terminal``, ``origin``, ``last``
     - ``feature_names``
   * - ``NestedFrailtyModel``
     - ``"model": "NestedFrailtyModel"``
     - ``baseline``, ``family``, ``how``, ``params``, ``n_covariates``, ``regression``, ``held``, ``covariance``, ``cluster_ids``, ``item_ids``, ``item_cluster``, ``item_events``, ``item_exposure``, ``maximum``
     - ``feature_names``
   * - ``JointFrailtyModel``
     - ``"model": "JointFrailtyModel"``
     - ``family``, ``time_scale``, ``params``, ``n_covariates``, ``held``, ``covariance``, ``frailty_ids``, ``frailty_values``, ``maximum``
     - ``feature_names``
   * - ``ProportionalIntensityModel``
     - ``"model": "ProportionalIntensityModel"``
     - ``kind``, ``dist``, ``param_names``, ``params``, ``coeffs``, ``covariance``, ``maximum``
     - ``feature_names``
   * - ``RecurrentCoxFrailtyModel``
     - ``"model": "RecurrentCoxFrailtyModel"``
     - ``family``, ``tie_method``, ``beta``, ``theta``, ``theta_given``, ``center``, ``x``, ``h0``, ``covariance``, ``_neg_ll``, ``log_likelihood_no_frailty``, ``maximum``, ``n_items``, ``n_events``, ``cluster_ids``, ``cluster_events``, ``cluster_exposure``
     - ``feature_names``
   * - ``RecurrentCoxModel``
     - ``"model": "RecurrentCoxModel"``
     - ``kind``, ``cox``, ``robust_covariance``, ``n_items``, ``n_events``, ``max_events``
     - ``strata``
   * - ``RenewalModel``
     - ``"model": "RenewalModel"``
     - ``family``, ``dist``, ``params``, ``restoration``, ``how``, ``covariance``, ``maximum``, ``kijima_type``
     - ``m``
   * - ``RenewalRegressionModel``
     - ``"model": "RenewalRegressionModel"``
     - ``family``, ``dist``, ``params``, ``restoration``, ``coeffs``, ``feature_names``, ``how``, ``covariance``, ``maximum``, ``m``
     - ``kijima_type``
   * - ``JelinskiMorandaModel``
     - ``"model": "JelinskiMorandaModel"``
     - ``params``, ``n``, ``how``, ``maximum``
     - ``test_time``, ``weighted_time``
   * - ``LittlewoodVerrallModel``
     - ``"model": "LittlewoodVerrallModel"``
     - ``params``, ``psi``, ``n``, ``how``, ``covariance``, ``maximum``
     - --
   * - ``DegradationModel``
     - ``"model": "DegradationModel"``
     - ``x``, ``y``, ``i``, ``units``, ``threshold``, ``path_model``, ``path_params``, ``pseudo_failure_times``, ``c``, ``life_model``, ``measurement_var``, ``path_param_mean``, ``path_param_cov``, ``path_param_sample_cov``, ``population_method``, ``path_selection``, ``Z``, ``how``, ``links``, ``path_param_fixed``, ``path_param_fixed_names``, ``path_param_link_cov``, ``maximum``
     - ``extrapolated``, ``running``, ``censored_units``, ``censored_at``, ``acceleration``, ``gamma``, ``stress_ref``, ``Z_cols``
   * - ``InducedFailureDistribution``
     - ``"model": "InducedFailureDistribution"``
     - ``samples``, ``threshold``, ``path_name``
     - ``stress``, ``law`` (what the exact distribution is built from, where there is one: the path, the mean and covariance of its parameters, the threshold and the side it is crossed from), ``rate`` (how fast the clock asked for runs, where not 1)
   * - ``WienerProcessModel``
     - ``"model": "WienerProcessModel"``
     - ``mu``, ``sigma``, ``threshold``, ``y0``, ``covariance``, ``_neg_ll``, ``ic_n``, ``maximum``
     - ``gamma``, ``stress_ref``, ``Z_cols``
   * - ``GammaProcessModel``
     - ``"model": "GammaProcessModel"``
     - ``alpha``, ``beta``, ``threshold``, ``y0``, ``covariance``, ``_neg_ll``, ``ic_n``, ``maximum``
     - ``gamma``, ``stress_ref``, ``Z_cols``
   * - ``DestructiveDegradationModel``
     - ``"model": "DestructiveDegradationModel"``
     - ``distribution``, ``transform``, ``direction``, ``beta``, ``sigma``, ``threshold``, ``_neg_ll``, ``transform_scores``, ``data``, ``maximum``
     - --
   * - ``CopulaModel``
     - ``"parameterization": "copula"``
     - ``copula``, ``params``, ``how``, ``margins``, ``maximum``
     - ``rotation``, ``_neg_ll``, ``ic_n``, ``k``, ``covariance``
   * - ``CopulaRegressionModel``
     - ``"parameterization": "copula-regression"``
     - ``copula``, ``dependence``, ``how``, ``margins``, ``maximum``
     - ``rotation``, ``dependence_names``, ``_neg_ll``, ``ic_n``, ``k``, ``covariance``
   * - ``BivariateNonParametric``
     - ``"parameterization": "bivariate-non-parametric"``
     - ``estimator``, ``x``, ``c``, ``n``
     - ``names``
   * - ``BivariateTurnbullModel``
     - ``"parameterization": "bivariate-turnbull"``
     - ``lower``, ``upper``, ``n``, ``rectangles``, ``mass``, ``max_iter``, ``maximum``
     - ``names``
   * - ``SurvivalTree``
     - ``"model": "SurvivalTree"``
     - ``kind``, ``n_features_split``, ``selection``, ``splitrule``, ``alpha_split``, ``min_split_gain``, ``root``, ``n_covariates``
     - --
   * - ``RandomSurvivalForest``
     - ``"model": "RandomSurvivalForest"``
     - ``kind``, ``n_trees``, ``bootstrap``, ``selection``, ``splitrule``, ``alpha_split``, ``min_split_gain``, ``trees``
     - --
   * - ``NeverOccurs``
     - ``"model": "NeverOccurs"``
     - --
     - --
   * - ``InstantlyOccurs``
     - ``"model": "InstantlyOccurs"``
     - --
     - --
   * - ``JointModel``
     - ``"model": "JointModel"``
     - ``distribution``, ``path_model``, ``links``, ``varying``, ``link``, ``survival``, ``params``, ``parameter_names``, ``aliased``, ``path_covariates``, ``hazard_covariates``, ``marker_reference``, ``centre``, ``covariate_means``, ``n_items``, ``n_events``, ``n_readings``, ``integration``, ``_neg_ll``, ``maximum``, ``covariance``
     - --
   * - ``EquivalenceModel``
     - ``"model": "EquivalenceModel"``
     - ``distribution``, ``clocks``, ``params``, ``parameter_names``, ``_neg_ll``, ``_null_neg_ll``, ``ic_n``
     - ``maximum``, ``covariance``, ``feature_names``, ``formula``, ``formula_meta``
   * - ``ServiceAgeingModel``
     - ``"model": "ServiceAgeingModel"``
     - ``distribution``, ``rate``, ``params``, ``parameter_names``, ``fixed``, ``reference_time``, ``rate_share``, ``longest_gap``, ``_neg_ll``, ``_null_neg_ll``, ``ic_n``
     - ``maximum``, ``covariance``, ``no_highest_point``
   * - ``BayesianParametric``
     - ``"model": "BayesianParametric"``
     - ``distribution``, ``offset``, ``lfp``, ``zi``, ``fixed``, ``method``, ``priors``, ``data``, ``posterior``, ``log_evidence``, ``diagnostics``, ``exact``, ``surpyval_version``
     - --
   * - ``BayesianRegression``
     - ``"model": "BayesianRegression"``
     - ``kind``, ``mle``, ``priors``, ``default_priors``, ``posterior``, ``data``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianCox``
     - ``"model": "BayesianCox"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianResult``
     - ``"model": "BayesianResult"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianRecurrence``
     - ``"model": "BayesianRecurrence"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianProportionalIntensity``
     - ``"model": "BayesianProportionalIntensity"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianCauseSpecific``
     - ``"model": "BayesianCauseSpecific"``
     - ``event_types``, ``models``, ``surpyval_version``
     - --
   * - ``BayesianRenewal``
     - ``"model": "BayesianRenewal"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianMixtureCure``
     - ``"model": "BayesianMixtureCure"``
     - ``kind``, ``mle``, ``priors``, ``default_priors``, ``posterior``, ``data``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianZeroInflated``
     - ``"model": "BayesianZeroInflated"``
     - ``kind``, ``mle``, ``priors``, ``default_priors``, ``posterior``, ``data``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianRoystonParmar``
     - ``"model": "BayesianRoystonParmar"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianFrailty``
     - ``"model": "BayesianFrailty"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianDegradation``
     - ``"model": "BayesianDegradation"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianProcessModel``
     - ``"model": "BayesianProcessModel"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianCompetingRisks``
     - ``"model": "BayesianCompetingRisks"``
     - ``causes``, ``surpyval_version``
     - ``models`` (each cause's fit), or ``joint`` for causes fitted together (the joint posterior, each cause's columns, distribution and priors, the engine, and under ``fit`` the data, the maximum-likelihood fit, the default priors and the diagnostics of the joint fit)
   * - ``BayesianMultiState``
     - ``"model": "BayesianMultiState"``
     - ``mle``, ``models``, ``draws``, ``surpyval_version``
     - --
   * - ``BayesianCompetingRisksRegression``
     - ``"model": "BayesianCompetingRisksRegression"``
     - ``causes``, ``models`` (each cause's Bayesian regression), ``surpyval_version``
     - --
   * - ``BayesianMultiStateRegression``
     - ``"model": "BayesianMultiStateRegression"``
     - ``mle``, ``models`` (each transition's Bayesian regression), ``draws``, ``surpyval_version``
     - --
   * - ``BayesianPanelMultiState``
     - ``"model": "BayesianPanelMultiState"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianPanelMultiStateRegression``
     - ``"model": "BayesianPanelMultiStateRegression"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianJelinskiMoranda``
     - ``"model": "BayesianJelinskiMoranda"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --
   * - ``BayesianLittlewoodVerrall``
     - ``"model": "BayesianLittlewoodVerrall"``
     - ``target``, ``priors``, ``default_priors``, ``posterior``, ``diagnostics``, ``surpyval_version``
     - --


Readers and helpers
-------------------

.. autofunction:: surpyval.serialisation.from_dict

.. autofunction:: surpyval.serialisation.from_json

.. autofunction:: surpyval.serialisation.encode_non_finite

.. autofunction:: surpyval.serialisation.decode_non_finite

.. autofunction:: surpyval.serialisation.required_schema

Declaring a model's dictionary
------------------------------

Many model classes do not write their ``to_dict`` and ``from_dict``:
they declare their dictionary's entries on ``SerialisableMixin`` and
both are made from the declaration (see "A model's DataFrame entry point
and its saved dictionary" in :doc:`Contributing`). The dictionaries are
those described above, key for key.

.. autoclass:: surpyval.serialisation.Field

.. autoclass:: surpyval.serialisation.Codec
   :members: reading, numbers

.. autoclass:: surpyval.serialisation.Entry
   :members: write, read, restore, schema

.. autofunction:: surpyval.serialisation.declared_to_dict

.. autofunction:: surpyval.serialisation.declared_from_dict
