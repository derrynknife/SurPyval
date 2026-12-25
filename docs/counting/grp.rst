Generalized Renewal Process
===========================

The generalized renewal (Kijima virtual-age) process: each repair
restores the system part of the way to new, by reducing its *virtual
age*, and the time to the next failure follows the lifetime
distribution conditional on that age. ``kijima="i"`` reduces only the
age added since the last repair, ``kijima="ii"`` the whole accumulated
age. The fit returns a :doc:`Renewal Model <renewal_model>`.

Data in which no item was watched after a failure show nothing of what a repair
does, so every ``q`` fits them equally well: they are refused
(``NoFiniteMaximumError``). Fit the times to first failure instead, with a
lifetime distribution.

.. autodata:: surpyval.recurrent.renewal.generalized_renewal.GeneralizedRenewal
   :no-value:

   .. automethod:: surpyval.recurrent.renewal.generalized_renewal.GeneralizedRenewal.fit
   .. automethod:: surpyval.recurrent.renewal.generalized_renewal.GeneralizedRenewal.fit_bayes
   .. automethod:: surpyval.recurrent.renewal.generalized_renewal.GeneralizedRenewal.fit_from_df
   .. automethod:: surpyval.recurrent.renewal.generalized_renewal.GeneralizedRenewal.from_params
   .. automethod:: surpyval.recurrent.renewal.generalized_renewal.GeneralizedRenewal.kijima_i
   .. automethod:: surpyval.recurrent.renewal.generalized_renewal.GeneralizedRenewal.kijima_ii
