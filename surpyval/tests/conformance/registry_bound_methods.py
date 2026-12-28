"""Which kinds of bound each bound method offers beyond those its case
sweeps (see ``registry.py`` and ``test_options.py``, property
``cb_method``).

Every bound method takes ``method=``, and each of ``"wald"``, ``"lr"``,
``"bootstrap"``, ``"exact"``, ``"bca"`` (the BCa bootstrap interval) and
``"parametric_bootstrap"`` (data simulated from the fit, #1730) is
offered or refused by name. A kind a case's
``Bound``s sweep is offered. A kind listed here is offered too, but not
swept on that case: the sweep runs on a representative of the family
(the registry's choice, for cost). Every other kind must be refused.
So a method that takes ``method=`` and ignores it fails: the kind it
was asked for is neither declared nor refused.

:data:`ALSO_OFFERED` is by model class, then bound method;
:data:`ALSO_OFFERED_CASE` gives the cases that differ from their class
(the data or the fit decides: a probability-plotting fit's own
bounds, a fit with no covariance), an empty tuple
where the case offers none of them. A new model needs an entry only
for a kind it offers and does not sweep.
"""

ALSO_OFFERED: dict[str, dict[str, tuple[str, ...]]] = {
    "AalenAdditiveModel": {
        "cb": ("bootstrap",),
    },
    "CauseSpecificAndersenGill": {
        "cif_cb": ("bootstrap",),
        "total_cif_cb": ("bootstrap",),
    },
    "CauseSpecificFrailty": {
        "cif_cb": ("lr", "bootstrap", "bca"),
        "iif_cb": ("lr", "bootstrap", "bca"),
        "total_cif_cb": ("bootstrap", "bca"),
        "total_iif_cb": ("lr", "bootstrap", "bca"),
        "correlation_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
    },
    "CompetingRisks": {
        "cb": ("bootstrap",),
        "rmtl": ("bootstrap",),
    },
    "CoxAalenModel": {
        "cb": ("bootstrap",),
        "param_cb": ("bootstrap",),
        "quantile_cb": ("bootstrap",),
    },
    "CopulaModel": {
        "kendall_tau_cb": ("bootstrap", "bca"),
        "spearman_rho_cb": ("bootstrap", "bca"),
    },
    "CopulaRegressionModel": {
        "kendall_tau_cb": ("lr", "bootstrap", "bca"),
        "spearman_rho_cb": ("lr", "bootstrap", "bca"),
    },
    "CompetingRisksFrailty": {
        "cb": ("bca",),
        "param_cb": ("bca",),
        "quantile_cb": ("bootstrap", "bca"),
        "iif_cb": ("bootstrap", "bca"),
    },
    "DiscreteTimeCompetingRisksModel": {
        "cb": ("bca",),
        "iif_cb": ("bca",),
        "param_cb": ("bca",),
    },
    "DiscreteTimeMultiState": {
        "cb": ("bca",),
        "length_of_stay_cb": ("bca",),
        "param_cb": ("bca",),
        "probability_of_reaching_cb": ("bca",),
    },
    "DiscreteTimeRegressionModel": {
        "cb": ("bca",),
        "param_cb": ("bca",),
    },
    "CoxFrailtyModel": {
        "cb": ("bca",),
        "kendall_tau_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("wald", "bca"),
    },
    "CoxMixedEffectsModel": {
        "cb": ("bca",),
        "param_cb": ("wald", "bca"),
    },
    "AdditiveHazardsModel": {
        "cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap",),
    },
    "FrailtyModel": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "kendall_tau_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("bca",),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "ProportionalOddsModel": {
        "param_cb": ("bca",),
    },
    "DistributionalRegressionModel": {
        "cb": ("lr", "bootstrap", "bca"),
        "cs_cb": ("lr", "bootstrap", "bca"),
        "mean_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
        "rmst_cb": ("lr", "bootstrap", "bca"),
    },
    "JointModel": {
        "cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
    },
    "ExcessHazard": {
        "cb": ("bca",),
        "param_cb": ("bca",),
    },
    "GhoshLinModel": {
        "mcf_cb": ("bca",),
        "param_cb": ("bca",),
    },
    "RecurrentCoxFrailtyModel": {
        "cif_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
    },
    "RecurrentCoxModel": {
        "cif_cb": ("bootstrap",),
        "param_cb": ("bootstrap", "bca"),
    },
    "RelativeSurvival": {
        "cb": ("bootstrap",),
    },
    "SemiParametricRegressionModel": {
        "cb": ("bootstrap",),
        "param_cb": ("bca",),
    },
    "RoystonParmarModel": {
        "cb": ("bca",),
        **{
            method: ("bootstrap", "bca")
            for method in ("quantile_cb", "mean_cb", "param_cb")
        },
        "mrl_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "EquivalenceModel": {
        "cb": ("wald", "bca"),
        "cb_at_usage": ("wald", "bca"),
        "param_cb": ("wald", "bca"),
        "quantile_cb_at_usage": ("bca",),
        "mean_cb_at_usage": ("bootstrap", "bca"),
    },
    "ServiceAgeingModel": {
        "cb": ("wald", "bca"),
        "param_cb": ("wald", "bca"),
        "cb_at_interval": ("wald", "bca"),
        "quantile_cb_at_interval": ("wald", "bca"),
        "mean_cb_at_interval": ("wald", "bca"),
        "interval_effect_cb": ("wald", "bca"),
        "ageing_rate_cb": ("wald", "bca"),
    },
    "LandmarkCox": {
        "cb": ("bootstrap",),
    },
    "MixtureModel": {
        "cb": ("bca",),
        "param_cb": ("wald", "bca"),
        "quantile_cb": ("bca",),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "mrl_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    **{
        model: {
            "cb": ("bca",),
            "mean_cb": ("bootstrap", "bca"),
            "param_cb": ("bca",),
            "quantile_cb": ("bootstrap", "bca"),
        }
        for model in ("GammaProcessModel", "WienerProcessModel")
    },
    "DegradationModel": {
        "quantile_cb": ("bca",),
    },
    "FineGrayModel": {
        "param_cb": ("bootstrap", "bca"),
    },
    "DestructiveDegradationModel": {
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "Parametric": {
        "cb": ("lr", "bootstrap", "bca"),
        "cs_cb": ("lr", "bootstrap", "bca"),
        "mean_cb": ("lr", "bootstrap", "bca"),
        "mrl_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
        "rmst_cb": ("lr", "bootstrap", "bca"),
    },
    "MultiState": {
        "cb": ("bootstrap",),
    },
    "PanelMultiState": {
        "cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "sojourn_cb": ("lr", "bootstrap", "bca"),
    },
    "PanelMultiStateRegression": {
        "cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "sojourn_cb": ("lr", "bootstrap", "bca"),
    },
    "ParametricCompetingRisks": {
        method: ("lr", "bootstrap", "bca")
        for method in ("cb", "rmtl", "quantile_cb", "mean_cb", "iif_cb")
    },
    "ParametricCompetingRisksRegression": {
        method: ("lr", "bootstrap", "bca")
        for method in ("cb", "quantile_cb", "mean_cb", "iif_cb")
    },
    "ParametricMultiState": {
        "cb": ("lr", "bootstrap", "bca"),
        "length_of_stay_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("bca",),
    },
    "ParametricMultiStateRegression": {
        "cb": ("lr", "bootstrap", "bca"),
        "length_of_stay_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("bca",),
    },
    "ParametricPanelMultiState": {
        "cb": ("lr", "bootstrap", "bca"),
        "length_of_stay_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
    },
    "ParametricPanelMultiStateRegression": {
        "cb": ("lr", "bootstrap", "bca"),
        "length_of_stay_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
    },
    # The likelihood ratio and the case bootstrap over the systems
    # (#1634), swept on CrowAMSAA and GoelOkumoto, and the parametric
    # bootstrap (#1730), swept on CrowAMSAA (registry_cases.py).
    "ParametricRecurrenceModel": {
        method: ("lr", "bootstrap", "bca", "parametric_bootstrap")
        for method in (
            "param_cb",
            "cif_cb",
            "iif_cb",
            "mtbf_cb",
            "remaining_faults_cb",
            # the answers asked of a growth model (#1823)
            "expected_events_cb",
            "next_failure_sf_cb",
            "time_to_intensity_cb",
            "time_to_reliability_cb",
            "release_time_cb",
            # the time to the next failure
            "next_failure_qf_cb",
            "next_failure_mean_cb",
        )
    },
    # One campaign: the parametric bootstrap (#1730), campaigns simulated
    # from the fit; the case bootstrap is refused (one series).
    "JelinskiMorandaModel": {
        method: ("parametric_bootstrap",)
        for method in (
            "param_cb",
            "remaining_faults_cb",
            "current_rate_cb",
            "mtbf_cb",
            "next_failure_sf_cb",
            "next_failure_mean_cb",
        )
    },
    "LittlewoodVerrallModel": {
        method: ("parametric_bootstrap",)
        for method in (
            "param_cb",
            "current_rate_cb",
            "mtbf_cb",
            "next_failure_sf_cb",
            "next_failure_qf_cb",
            "next_failure_mean_cb",
        )
    },
    # The case bootstrap over the systems (#1634), and the parametric
    # bootstrap (#1730).
    **{
        model: {
            method: ("bootstrap", "bca", "parametric_bootstrap")
            for method in (
                "param_cb",
                "next_failure_sf_cb",
                "next_failure_qf_cb",
            )
        }
        for model in ("RenewalModel", "RenewalRegressionModel")
    },
    # The likelihood ratio and the case bootstrap over the systems
    # (#1634), each type's and the totals', and the parametric bootstrap
    # (#1730).
    "CauseSpecificNHPP": {
        method: ("lr", "bootstrap", "bca", "parametric_bootstrap")
        for method in (
            "cif_cb",
            "iif_cb",
            "mtbf_cb",
            "total_cif_cb",
            "total_iif_cb",
            "total_mtbf_cb",
        )
    },
    "CauseSpecificProportionalIntensity": {
        method: ("lr", "bootstrap", "bca", "parametric_bootstrap")
        for method in (
            "cif_cb",
            "iif_cb",
            "mtbf_cb",
            "total_cif_cb",
            "total_iif_cb",
            "total_mtbf_cb",
        )
    },
    "ProportionalIntensityModel": {
        method: ("lr", "bootstrap", "bca", "parametric_bootstrap")
        for method in ("param_cb", "cif_cb", "iif_cb")
    },
    # The likelihood ratio on the functions, and the bootstrap over the
    # clusters (units) on them and the parameters (#1634).
    "SharedFrailtyModel": {
        "cif_cb": ("lr", "bootstrap", "bca"),
        "iif_cb": ("lr", "bootstrap", "bca"),
        "mcf_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
    },
    "NestedFrailtyModel": {
        "cif_cb": ("lr", "bootstrap", "bca"),
        "iif_cb": ("lr", "bootstrap", "bca"),
        "mcf_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
    },
    "JointFrailtyModel": {
        "cif_cb": ("lr", "bootstrap", "bca"),
        "iif_cb": ("lr", "bootstrap", "bca"),
        "mcf_cb": ("lr", "bootstrap", "bca"),
        "sf_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
    },
    "ParametricRegressionModel": {
        "cb": ("lr", "bootstrap", "bca"),
        "cs_cb": ("lr", "bootstrap", "bca"),
        "mean_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
        "rmst_cb": ("lr", "bootstrap", "bca"),
    },
}

ALSO_OFFERED_CASE: dict[str, dict[str, tuple[str, ...]]] = {
    "CompetingRisksProportionalHazards[Cox]": {
        "param_cb": ("lr", "bootstrap", "bca"),
    },
    "CompetingRisksProportionalHazards[Fine-Gray]": {
        "param_cb": ("bootstrap", "bca"),
    },
    "Bernoulli": {
        "param_cb": ("bootstrap", "bca"),
    },
    # Censored rows: the estimates alone, and no bound of any kind (#2524)
    "Uniform[censored]": {
        method: ()
        for method in (
            "cb",
            "cs_cb",
            "mean_cb",
            "mrl_cb",
            "param_cb",
            "quantile_cb",
            "rmst_cb",
        )
    },
    # The fixture's fit ran a onto the smallest observation, where the
    # likelihood is unbounded: no maximum, so no bound of any kind, each
    # refused by name whatever its method= (#1862, the maintainer, 19 Dec
    # 2026); the case sweeps none (registry_cases.py, _NO_BOUNDS)
    "Beta4": {
        method: ()
        for method in (
            "cb",
            "cs_cb",
            "mean_cb",
            "mrl_cb",
            "param_cb",
            "quantile_cb",
            "rmst_cb",
        )
    },
    "BetaGeometric": {
        "cb": ("lr", "bootstrap", "bca"),
        "mrl_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
    },
    "Binomial": {
        "param_cb": ("bootstrap", "bca"),
    },
    # (CoxPH's NPMLE with no estimated coefficient: param_cb has no
    # parameter to bound, and answers lr and the bootstrap with an empty
    # result, as the class does with coefficients)
    "CoxPH[right-truncated]": {
        "param_cb": ("lr", "bootstrap"),
    },
    "Dabrowska": {
        "cb": ("wald",),
    },
    "DiscreteWeibull": {
        "cb": ("lr", "bootstrap", "bca"),
        "mrl_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
    },
    "Discretize(Weibull)": {
        "cb": ("lr", "bootstrap", "bca"),
        "mrl_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
    },
    "PromotionTime(Weibull)": {
        "cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "ExpoWeibull": {
        "cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "Exponential[lfp]": {
        "cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "Exponential[offset]": {
        "cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "Exponential[zi]": {
        "cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "FixedEventProbability": {
        "param_cb": ("bootstrap", "bca"),
    },
    "Gamma[lfp]": {
        "cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "Gamma[offset]": {
        "cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "Gamma[zi]": {
        "cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "Geometric": {
        "cb": ("bootstrap", "bca"),
        "mrl_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
    },
    # Likelihood-ratio bounds refused as a documented gap: the search can
    # stop short of the region's extreme with no warning (maintainer, 19
    # Dec 2026; test_additive_lr_gap.py); the bootstrap stays.
    "GammaAH": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    # Likelihood-ratio bounds refused as a documented gap: the search can
    # stop short of the region's extreme with no warning (maintainer, 19
    # Dec 2026; test_additive_lr_gap.py); the bootstrap stays.
    "GumbelAH": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bca",),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    # (no copula parameter: IFM's estimate is the joint maximum, so the
    # profile-likelihood bounds are offered, #1636; the other copula
    # cases are IFM fits that estimated their margins, and refuse them)
    "IndependenceCopula": {
        "cb": ("lr",),
        "kendall_tau_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr",),
        "spearman_rho_cb": ("lr", "bootstrap", "bca"),
    },
    # Likelihood-ratio bounds refused as a documented gap: the region can
    # hold a second piece the search stops short of with no warning
    # (test_additive_lr_gap.py); the bootstrap stays.
    "LogNormalAH": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "LogNormalAFT": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "LogNormalDistributional": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "LogNormal[MPP]": {
        "cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "LogNormal[lfp]": {
        "mean_cb": ("bootstrap", "bca"),
    },
    "LogNormal[offset]": {
        "cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "LogNormal[zi]": {
        "mean_cb": ("bootstrap", "bca"),
    },
    # Likelihood-ratio bounds refused as a documented gap: the search can
    # stop short of the region's extreme with no warning (maintainer, 19
    # Dec 2026; test_additive_lr_gap.py); the bootstrap stays.
    "LogisticAH": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bca",),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "NegativeBinomial": {
        "cb": ("bootstrap", "bca"),
        "mrl_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
    },
    # Likelihood-ratio bounds refused as a documented gap: the search can
    # stop short of the region's extreme with no warning (maintainer, 19
    # Dec 2026; test_additive_lr_gap.py); the bootstrap stays.
    "NormalAH": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bca",),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "Poisson": {
        "cb": ("lr", "bootstrap", "bca"),
        "mrl_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
    },
    "Rayleigh": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "mrl_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "Uniform": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("wald", "bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "mrl_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "VineCopula[D=3]": {
        "param_cb": ("bootstrap", "bca"),
    },
    "VineCopula[D=3,censored]": {
        "param_cb": ("bootstrap", "bca"),
    },
    "Weibull": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "mrl_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "WeibullAH": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "WeibullAL[PowerExponential]": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "WeibullDistributional": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "WeibullMixtureCure": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "WeibullPH": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "WeibullPO": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "WeibullPromotionTimeCure": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "WeibullZeroInflated": {
        "cs_cb": ("bootstrap", "bca"),
    },
    "Weibull[MPP]": {
        "cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
    },
    "Weibull[lfp-counts]": {
        "cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
        "rmst_cb": ("lr", "bootstrap", "bca"),
    },
    "Weibull[lfp]": {
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "mrl_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "Weibull[offset]": {
        "cb": ("bootstrap", "bca"),
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "mrl_cb": ("bootstrap", "bca"),
        "param_cb": ("bootstrap", "bca"),
        "quantile_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
    },
    "Weibull[xcnt]": {
        "cb": ("lr", "bootstrap", "bca"),
        "mrl_cb": ("lr", "bootstrap", "bca"),
        "param_cb": ("lr", "bootstrap", "bca"),
        "quantile_cb": ("lr", "bootstrap", "bca"),
        "rmst_cb": ("lr", "bootstrap", "bca"),
    },
    "Weibull[zi]": {
        "cs_cb": ("bootstrap", "bca"),
        "mean_cb": ("bootstrap", "bca"),
        "mrl_cb": ("bootstrap", "bca"),
        "rmst_cb": ("bootstrap", "bca"),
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
