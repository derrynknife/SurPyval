Imperfect Repair with Covariates
================================

The imperfect-repair models with each item's intensity multiplied by
``exp(beta'Z)`` of its covariates: ``ProportionalIntensityRenewal`` is the
:doc:`Generalized Renewal Process <grp>` (Kijima I and II) and
``ProportionalIntensityARA`` the :doc:`ARA model <ara>`. The covariates act
on the hazard at the item's virtual age, not on the age itself, so the
repair parameter means what it means without them. At ``q = 0`` (``rho =
1``) the model is the proportional hazards regression of the times between
failures, and at ``q = 1`` (``rho = 0``) a proportional-intensity Poisson
process (:doc:`NHPP Regression <nhpp_pi>`); ``repair_test()`` tests both.

The covariates are fixed for each item: an item whose rows differ is
refused by name. The fits return a ``RenewalRegressionModel``, a
:doc:`Renewal Model <renewal_model>` whose simulation methods take one
item's covariates.

.. autodata:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityRenewal
   :no-value:

   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityRenewal.fit
   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityRenewal.fit_from_df
   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityRenewal.from_params

.. autodata:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityARA
   :no-value:

   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityARA.fit
   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityARA.fit_from_df
   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityARA.from_params

.. autoclass:: surpyval.recurrent.renewal.renewal_regression.RenewalRegressionModel
   :members:
   :inherited-members:
