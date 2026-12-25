Regression on the Mean with a Terminal Event
============================================

``GhoshLin`` is Ghosh and Lin's proportional means model of recurrent events
whose histories a terminal event (scrapping, death) can end: the effect of
covariates on the mean number of events per unit, with none after the
terminal event. :doc:`TerminalMCF <terminal_mcf>` is the same mean without
covariates; :doc:`AndersenGill <recurrent_cox>` is a regression on the rate
while units live, and :doc:`JointFrailty <joint_frailty>` the parametric model
of both kinds of event. The theory is on :doc:`/Recurrent Event Regression
Analysis`, and a worked example on :doc:`/Recurrent Event Regression
Modelling with SurPyval`.

A group of units without an event has no finite coefficient, and the fit
refuses such data, naming the covariate. :doc:`mcf_diff <mcf_diff>` compares
such groups.

The fitter
----------

.. autodata:: surpyval.recurrent.regression.ghosh_lin.GhoshLin
   :no-value:

   .. automethod:: surpyval.recurrent.regression.ghosh_lin.GhoshLin.fit
   .. automethod:: surpyval.recurrent.regression.ghosh_lin.GhoshLin.fit_from_df

The fitted model
----------------

.. autoclass:: surpyval.recurrent.regression.ghosh_lin.GhoshLinModel
   :members:
   :inherited-members:
