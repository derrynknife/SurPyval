Generalized One Renewal Process
===============================

The G1 renewal process (Lam's geometric process, reparameterised): the
``j``-th inter-arrival time is the base lifetime scaled by
``(1 + q)**j``, so ``q < 0`` is a deteriorating system and ``q > 0`` an
improving one. The fit returns a :doc:`Renewal Model <renewal_model>`.

Data in which no item was watched after a failure show nothing of what a repair
does, so every ``q`` fits them equally well: they are refused
(``NoFiniteMaximumError``). Fit the times to first failure instead, with a
lifetime distribution.

.. autodata:: surpyval.recurrent.renewal.generalized_one_renewal.GeneralizedOneRenewal
   :no-value:

   .. automethod:: surpyval.recurrent.renewal.generalized_one_renewal.GeneralizedOneRenewal.fit
   .. automethod:: surpyval.recurrent.renewal.generalized_one_renewal.GeneralizedOneRenewal.fit_bayes
   .. automethod:: surpyval.recurrent.renewal.generalized_one_renewal.GeneralizedOneRenewal.fit_from_df
   .. automethod:: surpyval.recurrent.renewal.generalized_one_renewal.GeneralizedOneRenewal.from_params
