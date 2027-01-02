Mixture-Cure Regression
=======================

A fraction of the units never fails, and covariates act both on that
fraction and on the lifetime of the rest:
:math:`S(t \mid z) = 1 - \pi(z) + \pi(z) S_u(t \mid z)`. The model is the
limited-failure fit (``lfp=True``) with covariates, and a member of the
:doc:`distributional regressions <distributional>`, whose fits, bounds
and saved form it shares. The guide, with worked examples, is
:doc:`../Mixture-Cure Regression`.

Pre-built instances: ``WeibullMixtureCure``, ``LogNormalMixtureCure``,
``LogLogisticMixtureCure``, ``GammaMixtureCure`` and
``ExponentialMixtureCure``.

.. autofunction:: surpyval.univariate.regression.distributional.mixture_cure.MixtureCure

.. autoclass:: surpyval.univariate.regression.distributional.mixture_cure.MixtureCureFitter
    :members: fit, fit_from_df, random

.. autoclass:: surpyval.univariate.regression.distributional.mixture_cure.MixtureCureModel
    :members: susceptible_probability, cure_probability, cure_probability_cb, cure_given_survival, sf, ff, df, hf, Hf, qf, mean, follow_up, distribution_at, parameters_at, param_cb, to_dict

Promotion-time cure
-------------------

The bounded cumulative hazard (non-mixture) cure model,
:math:`S(t \mid z) = \exp\{-\theta(z) F_0(t)\}`, with the cure fraction
:math:`e^{-\theta(z)}`; with the covariates on :math:`\theta` (the
default) it is a proportional hazards model. Pre-built instances:
``WeibullPromotionTimeCure``, ``LogNormalPromotionTimeCure``,
``LogLogisticPromotionTimeCure``, ``GammaPromotionTimeCure`` and
``ExponentialPromotionTimeCure``.

.. autofunction:: surpyval.univariate.regression.distributional.promotion_time.PromotionTimeCure

.. autoclass:: surpyval.univariate.regression.distributional.promotion_time.PromotionTimeCureFitter
    :members: fit, fit_from_df, random

.. autoclass:: surpyval.univariate.regression.distributional.promotion_time.PromotionTimeCureModel
    :members: theta_at, susceptible_probability, cure_probability, cure_probability_cb, cure_given_survival, sf, ff, df, hf, Hf, qf, mean, follow_up, distribution_at, parameters_at, param_cb, to_dict
