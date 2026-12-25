Promotion-Time Distributions
============================

A lifetime distribution whose cumulative hazard rises to a ceiling
:math:`\theta`, so that a share :math:`e^{-\theta}` of the units never
fails: :math:`R(t) = \exp\{-\theta F_0(t)\}`, for a distribution
:math:`F_0` of your choice. It is the one-sample form of the
:doc:`promotion-time cure regression <../regression/mixture_cure>`, whose
``distribution_at`` returns one.

.. autofunction:: surpyval.univariate.parametric.distributions.promotion_time.PromotionTime

.. autoclass:: surpyval.univariate.parametric.distributions.promotion_time.PromotionTimeFitter
   :members: fit, from_params, sf, ff, df, hf, Hf, qf, isf, mean, moment
