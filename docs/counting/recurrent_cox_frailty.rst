Semi-Parametric Recurrent-Event Regression with a Frailty
=========================================================

``RecurrentCoxFrailty`` is the Andersen-Gill model with an unobserved
gamma or log-normal factor on each item's intensity (or each cluster's of
items), the baseline left unspecified. Use :doc:`recurrent_cox` for the
same model without the frailty and :doc:`shared_frailty` for a parametric
baseline. The theory is on :doc:`/Recurrent Event Regression Analysis`, and
a worked example on :doc:`/Recurrent Event Regression Modelling with
SurPyval`.

A covariate that separates the items with events from those without (a group
in which nothing happened) has no finite coefficient, whatever the frailty.
Such data are refused, naming the covariate; ``AndersenGill`` fits them with a
warning.

The fitter
----------

.. autodata:: surpyval.recurrent.regression.recurrent_cox_frailty.RecurrentCoxFrailty
   :no-value:

   .. automethod:: surpyval.recurrent.regression.recurrent_cox_frailty.RecurrentCoxFrailty.fit
   .. automethod:: surpyval.recurrent.regression.recurrent_cox_frailty.RecurrentCoxFrailty.fit_from_df
   .. automethod:: surpyval.recurrent.regression.recurrent_cox_frailty.RecurrentCoxFrailty.fit_tvc
   .. automethod:: surpyval.recurrent.regression.recurrent_cox_frailty.RecurrentCoxFrailty.fit_tvc_from_df

The fitted model
----------------

.. autoclass:: surpyval.recurrent.regression.recurrent_cox_frailty.RecurrentCoxFrailtyModel
   :members:
   :inherited-members:
