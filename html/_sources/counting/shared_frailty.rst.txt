Shared Frailty (Poisson Processes Whose Units Differ)
=====================================================

A fleet whose units differ by more than their covariates explain: each
unit (or cluster of units) has an unobserved frailty that multiplies its
intensity, gamma, log-normal, inverse Gaussian or positive stable (see
:doc:`/regression/frailty` for the last two), whose ``theta`` is
estimated with the intensity. It is fitted with ``frailty="gamma"`` (or
``"lognormal"``, ``"inverse_gaussian"``, ``"positive_stable"``) and optionally ``cluster=`` on ``CrowAMSAA.fit``,
``Duane.fit``, ``CoxLewis.fit``, ``SplineNHPP(...).fit``,
``ProportionalIntensityNHPP.fit`` and the software reliability growth models;
this is the model they return. A worked example is on
:doc:`/Recurrent Event Modelling with SurPyval`.

Data in which a group of items has no event have no best fit, with a frailty
as without: the likelihood keeps rising as the group's coefficient falls. They
are refused (``NoFiniteMaximumError``), naming the covariate; merge the group
with another, or leave the covariate out.

The fitted model
----------------

.. autoclass:: surpyval.recurrent.shared_frailty.SharedFrailtyModel
   :members:
   :inherited-members:

The frailty expectation
-----------------------

.. autofunction:: surpyval.recurrent.shared_frailty.mixed_poisson_log_moment

.. autofunction:: surpyval.recurrent.shared_frailty.frailty_moments
