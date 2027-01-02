Arithmetic Reduction of Age (ARA)
=================================

The ``ARA`` imperfect-repair model reduces a *virtual age* by a fraction
``rho`` of the age accumulated over the last ``m`` inter-arrival times (with
``m = numpy.inf`` the infinite-memory limit). ``rho = 1`` is as-good-as-new and
``rho = 0`` is as-bad-as-old. It returns a
:doc:`Renewal Model <renewal_model>`.

Data in which no item was watched after a failure show nothing of what a repair
does, so every ``rho`` fits them equally well: they are refused
(``NoFiniteMaximumError``). Fit the times to first failure instead, with a
lifetime distribution.

.. autodata:: surpyval.recurrent.renewal.ara.ARA
   :no-value:

   .. automethod:: surpyval.recurrent.renewal.ara.ARA.fit
   .. automethod:: surpyval.recurrent.renewal.ara.ARA.fit_bayes
   .. automethod:: surpyval.recurrent.renewal.ara.ARA.fit_from_df
   .. automethod:: surpyval.recurrent.renewal.ara.ARA.from_params
