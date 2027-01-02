Imperfect Repair with Covariates
================================

The imperfect-repair models with each item's intensity multiplied by
``exp(beta'Z)`` of its covariates: ``ProportionalIntensityRenewal`` is the
:doc:`Generalized Renewal Process <grp>` (Kijima I and II),
``ProportionalIntensityARA`` the :doc:`ARA model <ara>`,
``ProportionalIntensityARI`` the :doc:`ARI model <ari>` and
``ProportionalIntensityG1Renewal`` the :doc:`G1 process <g1_rp>`.

In the first two the covariates act on the hazard at the item's virtual age,
not on the age itself, so the repair parameter means what it means without
them. At ``q = 0`` (``rho =
1``) the model is the proportional hazards regression of the times between
failures, and at ``q = 1`` (``rho = 0``) a proportional-intensity Poisson
process (:doc:`NHPP Regression <nhpp_pi>`); ``repair_test()`` tests both.

In ``ProportionalIntensityARI`` they multiply the whole reduced intensity.
That is the same as multiplying the baseline intensity, because each
reduction is a share of the item's own past intensities, which carry the same
factor. ``rho = 0`` is a proportional-intensity Poisson process. Where a
falling baseline leaves nothing for a repair to take off, the intensity is 0
from there on, as in ``ARI``. In
``ProportionalIntensityG1Renewal`` they multiply the hazard of each time
between failures; ``q = 0`` is the proportional hazards regression of those
times.

The repair parameter is the same for every item, and the covariates are
fixed for each item: an item whose rows differ is refused by name. The fits return a ``RenewalRegressionModel``, a
:doc:`Renewal Model <renewal_model>` whose ``mcf``, ``count`` and simulation
methods take one item's covariates. ``mcf`` and ``count`` are calculated
where the plain model's are.

The chance that an item runs a further ``x`` without a failure, and the time to
its next failure, are predicted from its history and its covariates:
``next_failure_sf(x)`` and ``next_failure_qf(p)``, with the confidence bounds
``next_failure_sf_cb(x)`` and ``next_failure_qf_cb(p)``. For units that are not in
the data, give their ages and covariates:
``next_failure_sf_cb(x, age=[0, 100], Z=[[0], [1]])``.

Data proven to have no best estimate are refused with a
``NoFiniteMaximumError`` (a ``ValueError``) that names the covariates and
says what to do: a group of items without a failure, no item watched after a
failure, or times between failures that the covariates explain exactly.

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

.. autodata:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityARI
   :no-value:

   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityARI.fit
   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityARI.fit_from_df
   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityARI.from_params

.. autodata:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityG1Renewal
   :no-value:

   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityG1Renewal.fit
   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityG1Renewal.fit_from_df
   .. automethod:: surpyval.recurrent.renewal.renewal_regression.ProportionalIntensityG1Renewal.from_params

.. autoclass:: surpyval.recurrent.renewal.renewal_regression.RenewalRegressionModel
   :members:
   :inherited-members:
