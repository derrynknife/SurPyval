Non-Parametric Counting (MCF)
=============================

The non-parametric mean cumulative function (MCF) estimator for
recurrent events: the expected number of events per item by time
:math:`t`, estimated without assuming a process. It supports exact
events, right-censored end-of-observation rows, left truncation (delayed
entry), right truncation (``tr``, which ends an item's observation like an
end-of-observation row there) and gapped multi-window observation, and gives
confidence bounds
via ``mcf_cb``: from the jackknife variance over the items with Student's
t (by default), the Lawless-Nadeau robust variance with the normal quantile
(``variance="robust"``), or with ``method="bootstrap"`` the case bootstrap
over the items.
``NonParametricCounting.fit`` returns a fitted instance of the class
below.

.. autodata:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting
   :no-value:

   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.fit
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.fit_from_df
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.from_xrd
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.mcf
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.mcf_cb
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.plot
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.to_dict
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.from_dict
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.to_json
   .. automethod:: surpyval.recurrent.nonparametric.mcf.NonParametricCounting.from_json
