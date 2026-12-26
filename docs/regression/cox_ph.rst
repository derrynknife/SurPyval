Cox Proportional Hazards
========================

The semi-parametric proportional hazards model: the covariates multiply
a baseline hazard that is estimated non-parametrically,
:math:`h(x \mid Z) = h_0(x) e^{\beta' Z}`. ``CoxPH`` is an instance of
the fitter class below. Its fit methods cover ordinary data (``fit``,
``fit_from_df``, with right censoring, left truncation, a choice of tie
handling and optional strata) and time-varying covariates in start-stop
form (``fit_tvc``, ``fit_tvc_timeline`` and their ``_from_df``
versions), with penalised fits beside them (``fit(..., penalizer=...)`` for ridge,
lasso and elastic net; ``fit(..., firth=True)`` for Firth's penalty, which keeps the
estimates finite where a covariate separates the events from the
survivors); ``fit(..., time_interaction=)`` gives a covariate a coefficient
that changes with time, :math:`\beta + \gamma g(t)`. Given left- or
interval-censored rows, or right truncation (``tr``), ``fit`` maximises the full
likelihood instead, and returns the `Full-likelihood fit`_ below. The theory is in
:doc:`../regression analysis` and worked
examples are in :doc:`../Regression Modelling with SurPyval`.

Fitter
------

.. autoclass:: surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_
   :members:
   :inherited-members:
   :exclude-members: baseline, create_efron_ll_jac_hess, create_breslow_ll_jac_hess, create_exact_ll_jac_hess, create_kalbfleisch_prentice_ll_jac_hess

Fitted model
------------

The object returned by :meth:`CoxPH.fit <surpyval.univariate.regression.proportional_hazards.cox_ph.CoxPH_.fit>`
and the other fit methods. It exposes the usual survival functions at a
covariate vector (``sf``, ``ff``, ``df``, ``hf``, ``Hf``), the confidence
bounds on a predicted curve (``cb``, R's ``survfit(fit, newdata)``) and, for a
time-varying covariate, the survival along a covariate path: ``sf_tvc`` /
``Hf_tvc`` take a piecewise-constant
:class:`~surpyval.univariate.regression.tvc_schedule.StepSchedule` (or
``(xl, Z)`` arrays) or a continuously varying
:class:`~surpyval.univariate.regression.tvc_path.CovariatePath` (exact for
Cox: only the path at the baseline jump times counts), the same interface
the parametric families use, while the
older interval-oriented ``predict_tvc`` returns the survival at the baseline
jump times along a subject's ``(xl, xr]`` intervals.

.. autoclass:: surpyval.univariate.regression.semi_parametric_regression_model.SemiParametricRegressionModel
   :members:

Full-likelihood fit
-------------------

The model returned by ``CoxPH.fit`` for left- or interval-censored rows and
for right truncation, with or without causes (``e=``).

.. autoclass:: surpyval.univariate.regression.proportional_hazards.cox_npmle.CoxNPMLEModel
   :members:

Time-varying coefficients
-------------------------

The model returned by ``CoxPH.fit(..., time_interaction=...)``, and the
coefficient over time its ``time_varying_effect`` returns.

.. autoclass:: surpyval.univariate.regression.proportional_hazards.time_interaction.TimeVaryingCoefficientModel
   :members: time_varying_effect, summary, parameter_names, hf, Hf

.. autoclass:: surpyval.univariate.regression.proportional_hazards.time_interaction.TimeVaryingEffect
   :members:

Firth's fit
-----------

The ``firth`` attribute of a model fitted by ``CoxPH.fit(..., firth=True)``.

.. autoclass:: surpyval.univariate.regression.proportional_hazards.cox_firth.FirthResult
   :members: likelihood_ratio_test, to_dict, from_dict
   :exclude-members: alpha_ci, profile, lower, upper, p_values, chisq, wald_lower, wald_upper, wald_p, log_likelihood, log_likelihood_null, df, ties, count, index

``aic()``, ``bic()`` and ``aic_c()`` of a Firth fit raise this error,
which says why and what to use instead.

.. autoclass:: surpyval.univariate.regression.proportional_hazards.cox_firth.FirthRefusal

Case-cohort and nested case-control samples
-------------------------------------------

``CoxPH.fit_case_cohort`` and ``CoxPH.fit_nested_case_control`` fit the
Cox model to a sample of a cohort in which only some units had their
covariates measured. The guide is :doc:`../Case-Cohort and Nested Case-Control`.

.. autofunction:: surpyval.univariate.regression.proportional_hazards.case_cohort.fit_case_cohort

.. autofunction:: surpyval.univariate.regression.proportional_hazards.case_cohort.fit_nested_case_control

.. autoclass:: surpyval.univariate.regression.proportional_hazards.case_cohort.CaseCohortModel
   :members: covariance, standard_errors, summary

.. autoclass:: surpyval.univariate.regression.proportional_hazards.case_cohort.NestedCaseControlModel
   :members: covariance, standard_errors, summary, likelihood_ratio_test
