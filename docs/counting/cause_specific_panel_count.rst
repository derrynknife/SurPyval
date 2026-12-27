Panel Counts by Cause
=====================

Events counted at each unit's own inspections, each count split by cause
(failure mode): ``CauseSpecificPanelCountMCF`` estimates each cause's mean
cumulative function and ``CauseSpecificPanelCountRegression`` fits a
proportional means model to each. The rows are one per inspection and
cause, ``n`` the count (0 allowed) and ``e`` the cause. Each cause's
estimate is its own single-cause fit (:doc:`panel_count`); the bounds on
the total over the causes resample whole units with all their causes. The
regression refuses a cause that no unit of some group counted, naming the
cause and the covariate; the estimate without covariates takes it.
Worked examples are in :doc:`/Recurrent Event Modelling with SurPyval`.

.. autoclass:: surpyval.recurrent.competing_risks.nonparametric.cause_specific_panel_count_mcf.CauseSpecificPanelCountMCF
   :members:
   :inherited-members:

.. autoclass:: surpyval.recurrent.competing_risks.regression.cause_specific_panel_count_regression.CauseSpecificPanelCountRegression
   :members:
   :inherited-members:
