Arithmetic Reduction of Intensity (ARI)
=======================================

The ``ARI`` imperfect-repair model reduces the *failure intensity* directly by
a fraction ``rho`` of the intensity built up over the last ``m`` inter-arrival
times (with ``m = numpy.inf`` the infinite-memory limit). It differs from
``ARA`` whenever the baseline intensity varies with time, and returns a
:doc:`Renewal Model <renewal_model>`.

Data in which no item was watched after a failure show nothing of what a repair
does, so every ``rho`` fits them equally well: they are refused
(``NoFiniteMaximumError``). Fit the times to first failure instead, with a
lifetime distribution.

.. autodata:: surpyval.recurrent.renewal.ari.ARI
   :no-value:

   .. automethod:: surpyval.recurrent.renewal.ari.ARI.fit
   .. automethod:: surpyval.recurrent.renewal.ari.ARI.fit_bayes
   .. automethod:: surpyval.recurrent.renewal.ari.ARI.fit_from_df
   .. automethod:: surpyval.recurrent.renewal.ari.ARI.from_params
