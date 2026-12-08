"""Which kinds of bound each bound method offers beyond those its case
sweeps (see ``registry.py`` and ``test_options.py``, property
``cb_method``).

Every bound method takes ``method=``, and each of ``"wald"``, ``"lr"``
and ``"bootstrap"`` is offered or refused by name. A kind a case's
``Bound``s sweep is offered. A kind listed here is offered too, but not
swept on that case: the sweep runs on a representative of the family
(the registry's choice, for cost). Every other kind must be refused.
So a method that takes ``method=`` and ignores it fails: the kind it
was asked for is neither declared nor refused.

:data:`ALSO_OFFERED` is by model class, then bound method;
:data:`ALSO_OFFERED_CASE` gives the cases that differ from their class
(the data or the fit decides: a bootstrap that resamples exact and
right-censored rows only, a fit with no covariance), an empty tuple
where the case offers none of them. A new model needs an entry only
for a kind it offers and does not sweep.
"""

ALSO_OFFERED: dict[str, dict[str, tuple[str, ...]]] = {
    "CopulaModel": {
        "kendall_tau_cb": ("bootstrap",),
        "spearman_rho_cb": ("bootstrap",),
    },
    "CoxFrailtyModel": {
        "param_cb": ("wald",),
    },
    "CoxMixedEffectsModel": {
        "param_cb": ("wald",),
    },
    "DistributionalRegressionModel": {
        "cb": ("lr", "bootstrap"),
        "cs_cb": ("lr", "bootstrap"),
        "mean_cb": ("lr", "bootstrap"),
        "param_cb": ("lr", "bootstrap"),
        "quantile_cb": ("lr", "bootstrap"),
        "rmst_cb": ("bootstrap",),
    },
    "EquivalenceModel": {
        "cb": ("wald",),
        "cb_at_usage": ("wald",),
        "param_cb": ("wald",),
    },
    "MixtureModel": {
        "param_cb": ("wald",),
    },
    "Parametric": {
        "cb": ("lr", "bootstrap"),
        "cs_cb": ("lr",),
        "mean_cb": ("lr",),
        "mrl_cb": ("lr", "bootstrap"),
        "param_cb": ("lr", "bootstrap"),
        "quantile_cb": ("lr", "bootstrap"),
        "rmst_cb": ("lr", "bootstrap"),
    },
    "ParametricRegressionModel": {
        "cb": ("lr", "bootstrap"),
        "cs_cb": ("lr", "bootstrap"),
        "mean_cb": ("lr", "bootstrap"),
        "param_cb": ("lr", "bootstrap"),
        "quantile_cb": ("lr", "bootstrap"),
        "rmst_cb": ("bootstrap",),
    },
}

ALSO_OFFERED_CASE: dict[str, dict[str, tuple[str, ...]]] = {
    "Bernoulli": {
        "param_cb": (),
    },
    "BetaGeometric": {
        "cb": ("lr",),
        "mrl_cb": ("lr",),
        "param_cb": ("lr",),
        "quantile_cb": ("lr",),
    },
    "Binomial": {
        "param_cb": (),
    },
    "Dabrowska": {
        "cb": ("wald",),
    },
    "DiscreteWeibull": {
        "cb": ("lr",),
        "mrl_cb": ("lr",),
        "param_cb": ("lr",),
        "quantile_cb": ("lr",),
    },
    "Discretize(Weibull)": {
        "cb": ("lr",),
        "mrl_cb": ("lr",),
        "param_cb": ("lr",),
        "quantile_cb": ("lr",),
    },
    "ExpoWeibull": {
        "cb": ("bootstrap",),
        "mean_cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "Exponential[lfp]": {
        "cb": ("bootstrap",),
        "mean_cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "Exponential[offset]": {
        "cb": ("bootstrap",),
        "mean_cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "Exponential[zi]": {
        "cb": ("bootstrap",),
        "mean_cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "FixedEventProbability": {
        "param_cb": (),
    },
    "Gamma[lfp]": {
        "cb": ("bootstrap",),
        "mean_cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "Gamma[offset]": {
        "cb": ("bootstrap",),
        "mean_cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "Gamma[zi]": {
        "cb": ("bootstrap",),
        "mean_cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "Geometric": {
        "cb": (),
        "mrl_cb": ("lr",),
        "param_cb": (),
        "quantile_cb": ("lr",),
    },
    "GumbelAH": {
        "mean_cb": ("bootstrap",),
    },
    "IndependenceCopula": {
        "param_cb": ("lr",),
    },
    "LogNormalAFT": {
        "cs_cb": ("bootstrap",),
    },
    "LogNormalDistributional": {
        "cs_cb": ("bootstrap",),
    },
    "LogNormal[MPP]": {
        "cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": (),
    },
    "LogNormal[lfp]": {
        "mean_cb": (),
    },
    "LogNormal[offset]": {
        "cb": ("bootstrap",),
        "mean_cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "LogNormal[zi]": {
        "mean_cb": (),
    },
    "LogisticAH": {
        "mean_cb": ("bootstrap",),
    },
    "NegativeBinomial": {
        "cb": (),
        "mrl_cb": ("lr",),
        "param_cb": (),
        "quantile_cb": ("lr",),
    },
    "NormalAH": {
        "mean_cb": ("bootstrap",),
    },
    "Poisson": {
        "cb": ("lr",),
        "mrl_cb": ("lr",),
        "param_cb": ("lr",),
        "quantile_cb": ("lr",),
    },
    "Rayleigh": {
        "cb": ("bootstrap",),
        "cs_cb": (),
        "mean_cb": (),
        "mrl_cb": ("bootstrap",),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
        "rmst_cb": ("bootstrap",),
    },
    "Uniform": {
        "cb": ("bootstrap",),
        "cs_cb": ("wald",),
        "mean_cb": (),
        "mrl_cb": ("bootstrap",),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
        "rmst_cb": ("bootstrap",),
    },
    "VineCopula[D=3]": {
        "param_cb": ("bootstrap",),
    },
    "VineCopula[D=3,censored]": {
        "param_cb": ("bootstrap",),
    },
    "Weibull": {
        "cb": ("bootstrap",),
        "cs_cb": (),
        "mean_cb": (),
        "mrl_cb": ("bootstrap",),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
        "rmst_cb": ("bootstrap",),
    },
    "WeibullAH": {
        "cs_cb": ("bootstrap",),
    },
    "WeibullAL[PowerExponential]": {
        "cs_cb": ("bootstrap",),
    },
    "WeibullDistributional": {
        "cs_cb": ("bootstrap",),
    },
    "WeibullMixtureCure": {
        "cs_cb": ("bootstrap",),
    },
    "WeibullPH": {
        "cs_cb": ("bootstrap",),
    },
    "WeibullPO": {
        "cs_cb": ("bootstrap",),
    },
    "WeibullPromotionTimeCure": {
        "cs_cb": ("bootstrap",),
    },
    "WeibullZeroInflated": {
        "cs_cb": ("bootstrap",),
    },
    "Weibull[MPP]": {
        "cb": (),
        "param_cb": ("bootstrap",),
        "quantile_cb": (),
    },
    "Weibull[lfp-counts]": {
        "cb": ("lr",),
        "param_cb": ("lr",),
        "quantile_cb": ("lr",),
        "rmst_cb": ("lr",),
    },
    "Weibull[lfp]": {
        "cs_cb": (),
        "mean_cb": (),
        "mrl_cb": ("bootstrap",),
        "rmst_cb": ("bootstrap",),
    },
    "Weibull[offset]": {
        "cb": ("bootstrap",),
        "cs_cb": (),
        "mean_cb": (),
        "mrl_cb": ("bootstrap",),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
        "rmst_cb": ("bootstrap",),
    },
    "Weibull[xcnt]": {
        "cb": ("lr",),
        "mrl_cb": ("lr",),
        "param_cb": ("lr",),
        "quantile_cb": ("lr",),
        "rmst_cb": ("lr",),
    },
    "Weibull[zi]": {
        "cs_cb": (),
        "mean_cb": (),
        "mrl_cb": ("bootstrap",),
        "rmst_cb": ("bootstrap",),
    },
}


def also_offered(case, method: str) -> tuple[str, ...]:
    """The kinds ``method`` of ``case``'s model offers and the case does
    not sweep."""
    own = ALSO_OFFERED_CASE.get(case.name, {})
    if method in own:
        return own[method]
    cls = case.model_class.rsplit(".", 1)[-1]
    return ALSO_OFFERED.get(cls, {}).get(method, ())
