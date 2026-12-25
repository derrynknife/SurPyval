Renewal Model
=============

The fitted-model object returned by the renewal / virtual-age fitters
(``GeneralizedRenewal``, ``GeneralizedOneRenewal``, ``ARA``, ``ARI``) and
by their ``from_params``. It holds the fitted lifetime
distribution (``model``, a :doc:`Parametric <../univariate/parametric_class>`
model; for ``ARI`` the baseline intensity model) and the restoration
parameter (``q`` or ``rho``), and provides the expected number of events
(``mcf`` and ``plot``: these processes have no closed-form intensity, so it is
calculated numerically, or simulated for ``ARA`` and ``ARI`` with a finite
memory of 2 or more and where it is infinite), the probability of
each number of events (``count``: ``GeneralizedOneRenewal``, Kijima I, and
``ARA`` and ``ARI`` with ``m = 1``), for a ``GeneralizedOneRenewal`` the test of
whether the expected number is infinite (``infinite_count_test``), the
simulations (``count_terminated_simulation``,
``time_terminated_simulation``), inference (``standard_errors``,
``param_cb``) and diagnostic (``residuals``, ``trend_test``,
``cramer_von_mises``) behaviour, and the prediction of each unit's next
failures from its own history (``unit_states``, ``next_failure_sf``,
``next_failure_hf``; :func:`surpyval.forecast` for the expected failures of
the units over a horizon).

.. autoclass:: surpyval.recurrent.renewal.renewal_model.RenewalModel
   :members:
   :inherited-members:

.. autoclass:: surpyval.recurrent.renewal.event_counts.NewUnitCount
   :members:
   :inherited-members:

.. autoclass:: surpyval.recurrent.renewal.event_counts.InfiniteCountTestResult

.. autoclass:: surpyval.recurrent.renewal.event_counts.GapTrendResult
