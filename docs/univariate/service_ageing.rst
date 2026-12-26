Service Intervals
=================

A life that ages faster the longer since its last service, where a service
resets the rate of ageing and not the age. The guide, with worked examples,
is :doc:`../Service Intervals`.

Pre-built instances: ``WeibullServiceAgeing``, ``LogNormalServiceAgeing``,
``LogLogisticServiceAgeing``, ``GammaServiceAgeing`` and
``ExponentialServiceAgeing``.

.. automodule:: surpyval.univariate.service_ageing
    :exclude-members: ServiceAgeing, ServiceAgeingFitter, ServiceAgeingModel, ServicedLife

.. autofunction:: surpyval.univariate.service_ageing.ServiceAgeing

.. autoclass:: surpyval.univariate.service_ageing.ServiceAgeingFitter
    :members: fit, fit_from_df, fit_timeline, fit_timeline_from_df, from_params, names

.. autoclass:: surpyval.univariate.service_ageing.ServiceAgeingModel
    :members: dist_params, rate_params, ageing_rate, ageing_rate_cb, sf, ff, df, hf, Hf, qf, mean, at_interval, with_services, sf_at_interval, ff_at_interval, hf_at_interval, qf_at_interval, mean_at_interval, interval_effect, interval_effect_cb, cb, cb_at_interval, quantile_cb_at_interval, mean_cb_at_interval, param_cb, rate_lr_test, rate_score_test, covariance, standard_errors, random, reading, to_dict, from_dict

.. autoclass:: surpyval.univariate.service_ageing.ServicedLife
    :members: unit, effective_age, sf, ff, df, hf, Hf, qf, random, mean, rmst, cb, quantile_cb, mean_cb
