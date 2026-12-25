Bayesian Fitting
================

Bayesian fits of the parametric distributions: a prior (``surpyval.prior``)
times the likelihood of the data, by ``Distribution.fit_bayes`` and
``fit_bayes_from_df``. The result is a
:class:`~surpyval.bayes.BayesianParametric`. Worked examples, in plain
words first, are in :doc:`Bayesian Fitting with SurPyval`.

.. py:module:: surpyval.bayes

Fitting
-------

.. automethod:: surpyval.univariate.parametric.ParametricFitter.fit_bayes

.. automethod:: surpyval.univariate.parametric.ParametricFitter.fit_bayes_from_df

The model
---------

.. autoclass:: surpyval.bayes.BayesianParametric
   :members:

.. autoclass:: surpyval.bayes.Posterior
   :members:

Every family's fit
------------------

The regressions' and the other families' Bayesian fits share one layer:
a family gives a :class:`~surpyval.bayes.Target` (its likelihood, names,
ranges, units and simulation), and ``fit_target`` chooses the engine
(closed form where conjugate, the grid for one to three free parameters,
the Laplace approximation beyond) and returns a
:class:`~surpyval.bayes.BayesianResult`.

.. autoclass:: surpyval.bayes.BayesianResult
   :members:

.. autoclass:: surpyval.bayes.PredictiveCheck
   :members:

.. autoclass:: surpyval.bayes.BayesianDiagnosis
   :members:

.. autofunction:: surpyval.bayes.fit_target

.. autoclass:: surpyval.bayes.Target
   :members:

Cox regression
--------------

``CoxPH.fit_bayes``: a piecewise-constant baseline hazard with gamma
priors on its heights, which integrate out in closed form, with Efron's
ties (the default) or Breslow's; see "Cox
regression: a prior on a hazard ratio, no baseline family" in
:doc:`Bayesian Fitting with SurPyval`, and :mod:`surpyval.bayes.cox` for
the construction.

.. automethod:: surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit_bayes
   :no-index:

.. automethod:: surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit_bayes_from_df
   :no-index:

.. autoclass:: surpyval.bayes.BayesianCox
   :members:

.. autoclass:: surpyval.bayes.cox.PiecewiseExponentialPH
   :members:

Mixture-cure regression
-----------------------

``MixtureCure(dist).fit_bayes``; see "Cured fractions and mixtures" in
:doc:`Bayesian Fitting with SurPyval`. ``MixtureModel.fit_bayes``
refuses, pointing to :func:`surpyval.pymc.mixture_likelihood`.

.. automethod:: surpyval.univariate.regression.MixtureCureFitter.fit_bayes

.. automethod:: surpyval.univariate.regression.MixtureCureFitter.fit_bayes_from_df

.. autoclass:: surpyval.bayes.regression.BayesianMixtureCure
   :members: cure_probability, cure_cri

Recurrent-event processes
-------------------------

``CrowAMSAA.fit_bayes`` and ``HPP.fit_bayes``; see "Reliability growth
and repairable systems" in :doc:`Bayesian Fitting with SurPyval`. The
results, ``BayesianRecurrence``, ``BayesianProportionalIntensity`` and
``BayesianCauseSpecific``, are importable from ``surpyval.recurrent``
(for ``isinstance`` checks and loading saved fits); they are made by
``fit_bayes``, not built directly.

.. automethod:: surpyval.recurrent.parametric._bayes_fit.BayesFitMixin.fit_bayes

.. autoclass:: surpyval.recurrent.BayesianRecurrence
   :members:

.. autoclass:: surpyval.recurrent.bayes.CountPrediction
   :members:
   :inherited-members:

Every NHPP intensity (``Duane``, ``CoxLewis``, the software reliability
growth models) has the same ``fit_bayes``. With covariates, and by
failure cause:

.. automethod:: surpyval.recurrent.ProportionalIntensityNHPP.fit_bayes

.. automethod:: surpyval.recurrent.ProportionalIntensityHPP.fit_bayes

.. autoclass:: surpyval.recurrent.BayesianProportionalIntensity
   :members:

.. automethod:: surpyval.recurrent.CauseSpecificNHPP.fit_bayes

.. autoclass:: surpyval.recurrent.BayesianCauseSpecific
   :members:

Renewal and imperfect-repair processes
--------------------------------------

``GeneralizedRenewal.fit_bayes``, ``ARA.fit_bayes`` and
``ARI.fit_bayes``; see "Repairable systems: how good is a repair?" in
:doc:`Bayesian Fitting with SurPyval`. The posterior of the repair
parameter and a two-parameter life is computed on a grid sliced along
the repair parameter (:func:`~surpyval.recurrent.renewal.bayes.sliced_grid`).

.. automethod:: surpyval.recurrent.renewal._bayes_fit.RenewalBayesMixin.fit_bayes

.. autoclass:: surpyval.recurrent.renewal.bayes.BayesianRenewal
   :members:

.. autoclass:: surpyval.recurrent.renewal.bayes.SimulatedCount
   :members:
   :inherited-members:

.. autofunction:: surpyval.recurrent.renewal.bayes.sliced_grid

Degradation paths
-----------------

A fleet of units, each on a line of its own; see "Degradation paths: a small
fleet" in :doc:`Bayesian Fitting with SurPyval`.

.. automethod:: surpyval.degradation.degradation_analysis.DegradationAnalysis_.fit_bayes

.. automethod:: surpyval.degradation.degradation_analysis.DegradationAnalysis_.fit_bayes_from_df

.. automodule:: surpyval.degradation.path_bayes
   :no-members:

.. autoclass:: surpyval.degradation.path_bayes.BayesianDegradation
   :members:

.. autoclass:: surpyval.degradation.path_bayes.DegradationPopulation
   :members:

Degradation processes
---------------------

The Wiener and gamma processes' fits; see "Degradation processes" in
:doc:`Bayesian Fitting with SurPyval`.

.. automethod:: surpyval.degradation.WienerProcess.fit_bayes

.. automethod:: surpyval.degradation.GammaProcess.fit_bayes

.. autoclass:: surpyval.degradation.bayes.BayesianProcessModel
   :members:

.. autoclass:: surpyval.degradation.bayes.BayesianProcessRUL
   :members:

.. autoclass:: surpyval.degradation.bayes.PointClocks
   :members:

Competing risks and multi-state models
--------------------------------------

Each cause's (or transition's) likelihood is a factor of its own, so
these are compositions of the distributions' (or the regressions') fits,
except for competing risks with failures found in a window, where the
causes are fitted together; see "Competing risks and multi-state models"
in :doc:`Bayesian Fitting with SurPyval`.

.. automethod:: surpyval.univariate.competing_risks.ParametricCompetingRisks.fit_bayes

.. autoclass:: surpyval.univariate.competing_risks.parametric.bayes.BayesianCompetingRisks
   :members:

.. automethod:: surpyval.multistate.ParametricMultiState.fit_bayes
   :no-index:

.. autoclass:: surpyval.multistate.bayes.BayesianMultiState
   :members:

.. automethod:: surpyval.univariate.competing_risks.ParametricCompetingRisksRegression.fit_bayes

.. autoclass:: surpyval.univariate.competing_risks.regression.bayes.BayesianCompetingRisksRegression
   :members:

.. autoclass:: surpyval.univariate.competing_risks.regression.bayes.BayesianCompetingRisksAt
   :members:

.. automethod:: surpyval.multistate.ParametricMultiStateRegression.fit_bayes
   :no-index:

.. autoclass:: surpyval.multistate.bayes.BayesianMultiStateRegression
   :members:

Of states seen only at visits (panel data), where every transition's
parameters share one posterior:

.. automethod:: surpyval.multistate.ParametricPanelMultiState.fit_bayes
   :no-index:

.. autoclass:: surpyval.multistate.panel_bayes.BayesianPanelMultiState
   :members:
   :inherited-members:

.. automethod:: surpyval.multistate.ParametricPanelMultiStateRegression.fit_bayes
   :no-index:

.. autoclass:: surpyval.multistate.panel_bayes.BayesianPanelMultiStateRegression
   :members:
   :inherited-members:

Software reliability growth
---------------------------

.. autoclass:: surpyval.recurrent.software.bayes.BayesianJelinskiMoranda
   :members:
   :inherited-members:

.. autoclass:: surpyval.recurrent.software.bayes.BayesianLittlewoodVerrall
   :members:
   :inherited-members:

A target from a fitted model's likelihood region
------------------------------------------------

.. autoclass:: surpyval.bayes.region.RegionTarget
   :members:

Comparing fits
--------------

.. autofunction:: surpyval.bayes.compare

.. autoclass:: surpyval.bayes.PredictiveCriterion
   :members:

.. autoclass:: surpyval.bayes.PredictiveComparison
   :members:

Priors
------

.. py:module:: surpyval.bayes.prior

.. autofunction:: surpyval.bayes.prior.around

.. autofunction:: surpyval.bayes.prior.between

.. autofunction:: surpyval.bayes.prior.uniform

.. autofunction:: surpyval.bayes.prior.flat

.. autofunction:: surpyval.bayes.prior.fixed

.. autofunction:: surpyval.bayes.prior.from_distribution

.. autofunction:: surpyval.bayes.prior.on_quantities

.. autofunction:: surpyval.bayes.prior.on_function

.. autofunction:: surpyval.bayes.prior.from_model

.. autofunction:: surpyval.bayes.prior.from_data

.. autofunction:: surpyval.bayes.prior.from_fit

.. autofunction:: surpyval.bayes.prior.from_params

.. autofunction:: surpyval.bayes.prior.check

.. autoclass:: surpyval.bayes.prior.MultivariateNormal

.. autoclass:: surpyval.bayes.prior.PriorSpec

The likelihood
--------------

.. autofunction:: surpyval.bayes.log_likelihood_fn

.. autoclass:: surpyval.bayes.LogLikelihood
