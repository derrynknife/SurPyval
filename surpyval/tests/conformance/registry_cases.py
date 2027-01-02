"""Every case of the conformance registry (see ``registry.py``).

The univariate, competing-risks, recurrent, degradation and copula
cases, the DataFrame fit paths, the bound and option sweeps, and
how each case's fit is starved for the convergence test. The known
failures are applied in ``registry.py``.
"""

import functools
from dataclasses import replace
from typing import Any

import numpy as np
import pandas as pd

import surpyval as sp
from surpyval import degradation as dg
from surpyval import ml
from surpyval import multistate as ms
from surpyval import multivariate as mv
from surpyval import recurrent as rc
from surpyval.tests.conformance.registry_families import (
    BASELINES,
    BIVARIATE,
    CAUSES,
    CAUSES_REGRESSION,
    COUNTING,
    COUNTING_CAUSES,
    COUNTING_REGRESSION,
    REFIT_PROPERTIES,
    REGRESSION,
    STATES,
    STATES_REGRESSION,
    UNI_FUNCTIONS,
    UNIVARIATE,
    Bound,
    Case,
    _accelerated_life_family,
    _beta,
    _fit,
    _fitted,
    _frailty_family,
    _regression_family,
    _seeded,
    _semi_parametric,
    _trees,
    continuous,
    discrete,
    regression,
)
from surpyval.tests.conformance.registry_fixtures import (
    JOINT_ITEM,
    JOINT_MARKERS_ITEM,
    X_COP,
    X_COP3,
    X_CR,
    X_DESTR,
    X_DREG,
    X_JF,
    X_JOINT,
    X_MS,
    X_MSR,
    X_PANEL,
    X_PATH,
    X_PROC,
    X_REC,
    X_REG,
    X_UNI,
    Z_COP,
    Z_CR,
    Z_JF,
    Z_MS,
    Z_REC,
    Z_REG,
    beta4_interior_data,
    beta_geometric_data,
    binary_data,
    campaign_data,
    copula3_censored_data,
    copula3_data,
    copula_covariate_data,
    copula_data,
    cr_data,
    cure_data,
    destructive_data,
    discrete_cr_data,
    discrete_reg_data,
    entry_grouped_cr_data,
    equivalence_covariate_data,
    equivalence_data,
    exact_event_data,
    frailty_recurrent_data,
    frailty_recurrent_marked_data,
    genf_data,
    grouped_cr_data,
    grouped_reg_data,
    growth_data,
    joint_causes_data,
    joint_data,
    joint_frailty_data,
    joint_marker_causes_data,
    joint_markers_data,
    lfp_count_data,
    lfp_data,
    mixture_data,
    ms_count_data,
    ms_data,
    ms_interval_data,
    ms_truncated_data,
    nested_recurrent_data,
    offset_data,
    panel_causes_data,
    panel_count_data,
    panel_data,
    panel_misclassified_data,
    path_data,
    process_data,
    quantiles,
    recurrent_data,
    reg_data,
    relative_data,
    relative_reg_data,
    scattered_campaign_data,
    scramble,
    service_data,
    terminal_mcf_data,
    uni_data,
    uni_exact_data,
    uni_open_data,
    unit_interval_data,
    xcnt_data,
    zi_data,
    zi_reg_data,
)
from surpyval.univariate import competing_risks as cr
from surpyval.utils.recurrent_utils import handle_xicn


# ---------------------------------------------------------------------------
# Univariate cases
# ---------------------------------------------------------------------------
def _gompertz_fun(x, *params):
    from autograd import numpy as anp

    return params[0] * (anp.exp(params[1] * x) - 1)


GOMPERTZ = sp.CustomDistribution(
    "ConformanceGompertz",
    _gompertz_fun,
    ["nu", "b"],
    ((0, None), (0, None)),
    (0, np.inf),
)


def _nonparametric(name, data=uni_data, **kw):
    fitter = getattr(sp, name)

    def from_surpyval_data(d):
        data = sp.SurpyvalData(d["x"], d["c"], d["n"], tl=d.get("tl"))
        return fitter.fit(x=data.x, c=data.c, n=data.n, t=data.t)

    return Case(
        name=kw.pop("case_name", name),
        fitters=kw.pop("fitters", (f"surpyval.{name}",)),
        model_class="surpyval.NonParametric",
        interface=UNIVARIATE,
        data=data,
        fit=_fit(fitter),
        functions=UNI_FUNCTIONS + ("qf",),
        x=X_UNI,
        rows=kw.pop("rows", ("x", "c", "n")),
        times=kw.pop("times", ("x",)),
        paths={"surpyval_data": from_surpyval_data},
        draw=lambda m, s: m.random(15, random_state=s),
        explicit_seed=True,
        jump_functions=("hf", "df"),
        rtol=1e-9,
        exclude={
            "df_hf_sf": "a step function: hf and df are the jumps between "
            "the query points (Conventions, 'Function Conventions')",
            "qf_ff": "a step function: qf is a generalised inverse, so "
            "qf(ff(x)) is the step at or below x, not x",
            **kw.pop("exclude", {}),
        },
        **kw,
    )


#: The probability-plotting fits registered, with their pivotal bounds.
_MPP_FAMILIES = ("Weibull", "LogNormal")


def _univariate():
    # Gauss and Galton are other names for Normal and LogNormal.
    alias = {"Normal": "Gauss", "LogNormal": "Galton"}
    out = []
    for name in (
        "Weibull",
        "Exponential",
        "Gamma",
        "LogNormal",
        "LogLogistic",
        "ExpoWeibull",
        "GeneralizedGamma",
        "Gompertz",
        "InverseGaussian",
        "BirnbaumSaunders",
        "Rayleigh",
        "Normal",
        "Gumbel",
        "GumbelLEV",
        "Logistic",
    ):
        fitters = (f"surpyval.{name}",)
        if name in alias:
            fitters += (f"surpyval.{alias[name]}",)
        out.append(continuous(name, fitters=fitters))
    out.append(continuous("Uniform", data=uni_exact_data))
    # Censored rows: solved for (#2524), with the estimates and no bound
    out.append(
        continuous(
            "Uniform",
            case_name="Uniform[censored]",
            fitters=(),
            data=uni_open_data,
            exclude={
                "convergence[initial guess]": "it is solved for: no search, "
                "so no initial guess to leave"
            },
        )
    )
    # Complete data, on which the Exponential has its exact (chi-square)
    # interval (#1639); uni_data are progressively censored, and refuse it.
    out.append(
        continuous(
            "Exponential",
            case_name="Exponential[complete]",
            fitters=(),
            data=uni_exact_data,
            exclude={
                "convergence[initial guess]": "on complete data the "
                "Exponential's MLE is in closed form (r / sum x): no "
                "search, so no initial guess to leave"
            },
        )
    )
    # Complete data, on which the Gumbel has Lawless's conditional
    # (exact) intervals (#1672). (No type II case: on such a fixture the
    # rescale identity of sf, to 1e-13, fails far in the Gumbel's upper
    # tail, where exp(-e^z) amplifies the rounding of z by z e^z: a limit
    # of that check, not of the exact bounds. The shared type II path is
    # checked by Conditional's test against the two-dimensional integral,
    # test_exact_lawless.py, and the Weibull type II coverage study.)
    out.append(
        continuous(
            "Gumbel",
            case_name="Gumbel[complete]",
            fitters=(),
            data=uni_exact_data,
        )
    )
    # Complete data, on which the Weibull has Lawless's conditional
    # (exact) intervals (#1639).
    out.append(
        continuous(
            "Weibull",
            case_name="Weibull[complete]",
            fitters=(),
            data=uni_exact_data,
        )
    )
    # Complete data, on which the LogNormal has its exact (t, chi-square
    # and noncentral t) intervals (#1639).
    out.append(
        continuous(
            "LogNormal",
            case_name="LogNormal[complete]",
            fitters=(),
            data=uni_exact_data,
            exclude={
                "convergence[initial guess]": "on complete data the "
                "LogNormal's MLE is in closed form (the mean and standard "
                "deviation of log x): no search, so no initial guess to "
                "leave"
            },
        )
    )
    # On uni_data its maximum is at the edge P = 0 (the generalised
    # gamma); four parameters and the incomplete beta make each refit
    # about 0.5 s
    out.append(
        continuous("GeneralizedF", data=genf_data, slow=REFIT_PROPERTIES)
    )
    out.append(
        continuous(
            "Beta",
            data=unit_interval_data,
            x=np.array([0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95]),
            exclude={"units": "supported on [0, 1], not a scale family"},
        )
    )
    out.append(
        continuous(
            "Beta4",
            data=unit_interval_data,
            x=np.array([0.15, 0.2, 0.35, 0.5, 0.65, 0.75]),
            slow=frozenset({"*"}),
            exclude={
                "units": "its likelihood is unbounded (a shape below 1 "
                "puts infinite density at a support end), so the MLE has "
                "no maximum and stops where its search gave up, which "
                "depends on the units: shapes 1.00, 1.19 on the fixture, "
                "0.18, 0.18 on it times 7.3. The fit warns (No finite "
                "maximum, or not a verified maximum) and recommends "
                "how='MPS', which is unit-free: test_beta4_no_maximum.py "
                "(#385)"
            },
        )
    )
    # A Beta4 fit with a maximum (both ends outside the data, shapes
    # about 3.6), which keeps every bound: its Wald, bootstrap and BCa
    # bounds are swept here, as the fixture's (no maximum, every bound
    # refused, #1862) cannot be. Its likelihood-ratio bounds are offered
    # and not swept: from seconds to 2 minutes each at the default level,
    # and over 300 s on mrl and rmst (DECISIONS.md, 23 Dec 2026, #1945);
    # test_beta4_no_maximum.py checks the lower bound on alpha against an
    # independent profile.
    out.append(
        continuous(
            "Beta4",
            case_name="Beta4[interior]",
            fitters=(),
            data=beta4_interior_data,
            x=np.array([2.8, 3.1, 3.5, 3.9, 4.2]),
            # (the bootstrap, BCa and method= checks take 30 to 40 s each;
            # the fixture's case is all slow too)
            slow=frozenset({"*"}),
        )
    )
    # offset / limited failure population / zero-inflation, for the
    # half-line families where each is supported
    for name in ("Weibull", "Exponential", "Gamma", "LogNormal"):
        for variant, data in (
            ("offset", offset_data),
            ("lfp", lfp_data),
            ("zi", zi_data),
        ):
            out.append(
                continuous(
                    name,
                    case_name=f"{name}[{variant}]",
                    fitters=(),
                    data=data,
                    fixed={variant: True},
                    x=X_UNI + (5.0 if variant == "offset" else 0.0),
                    slow=(
                        frozenset() if name == "Weibull" else REFIT_PROPERTIES
                    ),
                    # the survival data to refit (#403), drawn from the
                    # lifetimes random draws (inf for a unit that never
                    # fails); one call, so a Generator seed is used once
                    draw=lambda m, s: m.random_data(15, random_state=s),
                    explicit_seed=True,
                )
            )
    out.append(
        continuous(
            "Weibull",
            case_name="Weibull[xcnt]",
            fitters=(),
            data=xcnt_data,
            rows=("x", "c", "n", "tl"),
            times=("x", "tl"),
            paths={},
        )
    )
    # Probability-plotting fits, whose bounds are the pivotal ones
    for name in _MPP_FAMILIES:
        out.append(
            continuous(
                name,
                case_name=f"{name}[MPP]",
                fitters=(),
                fixed={"how": "MPP"},
                exclude={
                    "convergence[initial guess]": "a closed-form "
                    "regression: no search, so no initial guess to leave",
                    "maximum": "not a maximum-likelihood fit: its "
                    "maximum is 'not applicable'",
                    "maximum[starved]": "not a maximum-likelihood fit",
                    "derivatives": "no likelihood is maximised, so no "
                    "gradient or Hessian is taken",
                    "cb_declared": "mean_cb, mrl_cb and rmst_cb refuse, as "
                    "documented: a probability-plotting fit's bounds are "
                    "the pivotal ones on sf/ff/Hf, the quantiles and the "
                    "parameters (swept)",
                },
            )
        )
    # A limited failure population in interval-censored counts, whose
    # default start ran p to its bound of 1 (#579)
    out.append(
        continuous(
            "Weibull",
            case_name="Weibull[lfp-counts]",
            fitters=(),
            data=lfp_count_data,
            fixed={"lfp": True},
            rows=("x", "c", "n"),
            times=("x",),
            paths={},
            slow=REFIT_PROPERTIES,
            draw=lambda m, s: m.random_data(15, random_state=s),
            explicit_seed=True,
        )
    )
    out.append(
        continuous(
            "ConformanceGompertz",
            fitter=GOMPERTZ,
            fitters=("surpyval.CustomDistribution",),
            # autograd through a user function: each refit takes ~0.4 s
            slow=REFIT_PROPERTIES,
        )
    )
    out.append(
        continuous(
            "PromotionTime(Weibull)",
            fitter=sp.PromotionTime(sp.Weibull),
            data=lfp_data,
            fitters=(
                "surpyval.PromotionTime",
                "surpyval.univariate.parametric.PromotionTimeFitter",
            ),
            slow=REFIT_PROPERTIES,
        )
    )
    # discrete
    out.append(discrete("Poisson"))
    for name in ("Geometric", "NegativeBinomial", "DiscreteWeibull"):
        out.append(discrete(name, start=1))
    out.append(
        discrete(
            "BetaGeometric",
            start=1,
            data=beta_geometric_data,
        )
    )
    discretized = sp.Discretize(sp.Weibull)
    out.append(
        discrete(
            "Discretize(Weibull)",
            fitter=discretized,
            start=1,
            fitters=(
                "surpyval.Discretize",
                "surpyval.univariate.parametric.DiscretizedFitter",
            ),
        )
    )
    out.append(
        Case(
            name="Binomial",
            fitters=("surpyval.Binomial",),
            model_class="surpyval.Parametric",
            interface=UNIVARIATE,
            data=lambda: {"x": np.array([2, 3, 1, 4, 3, 2])},
            fit=lambda d: sp.Binomial.fit(**d, n_trials=5),
            functions=UNI_FUNCTIONS + ("qf",),
            x=np.arange(0.0, 6.0),
            continuous=False,
            rows=("x",),
            paths={
                "from_params": lambda d: sp.Binomial.from_params(
                    sp.Binomial.fit(**d, n_trials=5).params
                )
            },
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            exclude={
                "units": "counts of successes out of n_trials",
                "counts": "Binomial.fit takes no counts",
            },
        )
    )
    for name in ("Bernoulli", "FixedEventProbability"):
        fitter = getattr(sp, name)
        out.append(
            Case(
                name=name,
                fitters=(f"surpyval.{name}",),
                model_class="surpyval.Parametric",
                interface=UNIVARIATE,
                data=binary_data,
                fit=_fit(fitter),
                # Bernoulli's qf inverts its ff since #344, and the flat
                # FixedEventProbability's is 0 or inf since #626.
                functions=("sf", "ff", "Hf", "qf"),
                # Bernoulli is defined at the outcomes 0 and 1 only.
                x=(
                    np.array([0.0, 1.0])
                    if name == "Bernoulli"
                    else np.array([0.0, 1.0, 2.0, 3.0, 5.0])
                ),
                continuous=False,
                rows=("x", "n"),
                paths={
                    "from_params": lambda d, f=fitter: f.from_params(
                        f.fit(**d).params
                    )
                },
                draw=lambda m, s: m.random(15, random_state=s),
                explicit_seed=True,
                exclude={
                    "units": "the outcomes are 0 and 1, not times",
                    "df_hf_sf": "only sf, ff and Hf are part of its model",
                    **(
                        {
                            "between_counts": "an outcome, not a count: "
                            "between 0 and 1 it is refused"
                        }
                        if name == "Bernoulli"
                        else {}
                    ),
                },
            )
        )
    out.append(
        Case(
            name="ExactEventTime",
            fitters=("surpyval.ExactEventTime",),
            model_class="surpyval.Parametric",
            interface=UNIVARIATE,
            data=exact_event_data,
            fit=_fit(sp.ExactEventTime),
            functions=("sf", "ff", "Hf", "qf"),
            x=np.array([1.0, 3.0, 3.4, 3.6, 4.5, 7.0]),
            paths={
                "from_params": lambda d: sp.ExactEventTime.from_params(
                    sp.ExactEventTime.fit(**d).params
                )
            },
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            exclude={
                "df_hf_sf": "a point mass: no density or hazard rate",
                "qf_ff": "a point mass: ff takes only the values 0 and 1",
                "seed_global": "a point mass: every draw is T, whatever "
                "the seed",
            },
        )
    )
    # The number of stages is an argument of the fit, not estimated
    out.append(continuous("Hypoexponential", fixed={"stages": 2}))
    no_data = "built from its parameters, not fitted to data"
    for name in ("NeverOccurs", "InstantlyOccurs"):
        cls = getattr(sp, name)
        out.append(
            Case(
                name=name,
                fitters=(),
                model_class=f"surpyval.{name}",
                interface=UNIVARIATE,
                data=dict,
                fit=lambda d, cls=cls: cls,
                functions=UNI_FUNCTIONS + ("qf",),
                x=np.array([0.0, 1.0, 5.0, 100.0]),
                rows=(),
                draw=lambda m, s: m.random(5, random_state=s),
                explicit_seed=True,
                exclude={
                    **{p: no_data for p in REFIT_PROPERTIES},
                    "df_hf_sf": "a point mass at 0 or infinity",
                    "qf_ff": "a point mass at 0 or infinity",
                    "seed_global": "a point mass: every draw is the same",
                },
            )
        )
    # non-parametric
    out.append(_nonparametric("KaplanMeier"))
    not_most_likely = {
        "maximum": "exp(-H) of an estimate of the cumulative hazard, which "
        "is not the most likely distribution and does not claim to be "
        "(maximum is 'not applicable')"
    }
    out.append(_nonparametric("NelsonAalen", exclude=not_most_likely))
    out.append(_nonparametric("FlemingHarrington", exclude=not_most_likely))
    out.append(
        _nonparametric(
            "Turnbull",
            data=xcnt_data,
            rows=("x", "c", "n", "tl"),
            times=("x", "tl"),
            # (so by default; test_maximum fits the Kaplan-Meier option)
            exclude=not_most_likely,
        )
    )
    # mixtures and splines
    out.append(
        Case(
            name="MixtureModel",
            fitters=("surpyval.MixtureModel",),
            model_class="surpyval.MixtureModel",
            interface=UNIVARIATE,
            data=mixture_data,
            fit=lambda d: _fit_mixture(d),
            functions=("sf", "ff", "df", "hf", "Hf", "qf"),
            x=np.array([1.0, 3.0, 5.0, 10.0, 22.0, 30.0, 45.0]),
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
        )
    )
    out.append(
        Case(
            name="RoystonParmar",
            fitters=("surpyval.RoystonParmar",),
            model_class="surpyval.univariate.parametric.RoystonParmarModel",
            interface=UNIVARIATE,
            data=uni_data,
            fit=_fit(sp.RoystonParmar),
            functions=UNI_FUNCTIONS + ("qf",),
            x=X_UNI,
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
        )
    )
    return out


def _fit_mixture(d):
    model = sp.MixtureModel(dist=sp.Weibull, m=2)
    model.fit(**d)
    return model


# ---------------------------------------------------------------------------
# Competing risks
# ---------------------------------------------------------------------------
def _competing_risks():
    def cr_from_df(d):
        df = pd.DataFrame({"x": d["x"], "e": d["e"], "n": d["n"]})
        return cr.CompetingRisks.fit_from_df(
            df, x_col="x", e_col="e", n_col="n", how="Nelson-Aalen"
        )

    def pcr_from_df(d):
        df = pd.DataFrame({"x": d["x"], "e": d["e"], "n": d["n"]})
        return cr.ParametricCompetingRisks.fit_from_df(
            df, x_col="x", e_col="e", n_col="n"
        )

    def crph_from_df(d, how="Cox"):
        df = pd.DataFrame(
            {"x": d["x"], "e": d["e"], "n": d["n"], "z0": d["Z"][:, 0]}
        )
        entry = {}
        if "tl" in d:
            df["tl"] = d["tl"]
            entry["tl_col"] = "tl"
        return cr.CompetingRisksProportionalHazards.fit_from_df(
            df,
            x_col="x",
            e_col="e",
            Z_cols=["z0"],
            n_col="n",
            model=how,
            **entry,
        )

    def crph_entry_data():
        # The cause-specific Cox model takes delayed entry (WP5b): every
        # third row enters at a third of its time, between event times.
        d = cr_data(True)
        d["tl"] = np.where(np.arange(d["x"].size) % 3 == 1, d["x"] / 3, 0.0)
        return d

    out = [
        Case(
            name=f"CompetingRisks[{method}]",
            fitters=(
                ("surpyval.univariate.competing_risks.CompetingRisks",)
                if method == "Nelson-Aalen"
                else ()
            ),
            model_class="surpyval.univariate.competing_risks.CompetingRisks",
            interface=CAUSES,
            data=cr_data,
            fit=_fit(cr.CompetingRisks, how=method),
            functions=("sf", "ff", "Hf"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            rows=("x", "e", "n"),
            paths=(
                {"fit_from_df": cr_from_df} if method == "Nelson-Aalen" else {}
            ),
            exclude=(
                {
                    "cif_sum": "documented: sf and ff report exp(-H) under "
                    "the Nelson-Aalen method, while cif is always "
                    "Aalen-Johansen, which sums to 1 - Kaplan-Meier (the "
                    "Kaplan-Meier case checks that)"
                }
                if method == "Nelson-Aalen"
                else {}
            ),
            rtol=1e-9,
        )
        for method in ("Nelson-Aalen", "Kaplan-Meier")
    ]

    def cr_entry_data():
        # Delayed entry: a third of the units from 0, the rest entering
        # part of the way to their exit, many after others have left.
        d = cr_data()
        share = np.tile([0.0, 0.3, 0.6], 8)[scramble(24)]
        d["tl"] = np.round(share * d["x"], 3)
        return d

    def cr_entry_from_df(d):
        df = pd.DataFrame(
            {"x": d["x"], "e": d["e"], "n": d["n"], "tl": d["tl"]}
        )
        return cr.CompetingRisks.fit_from_df(
            df,
            x_col="x",
            e_col="e",
            n_col="n",
            tl_col="tl",
            how="Kaplan-Meier",
        )

    out.append(
        Case(
            name="CompetingRisks[tl]",
            fitters=(),
            model_class="surpyval.univariate.competing_risks.CompetingRisks",
            interface=CAUSES,
            data=cr_entry_data,
            fit=_fit(cr.CompetingRisks, how="Kaplan-Meier"),
            functions=("sf", "ff", "Hf"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            rows=("x", "e", "n", "tl"),
            times=("x", "tl"),
            paths={"fit_from_df": cr_entry_from_df},
            rtol=1e-9,
        )
    )
    out.append(
        Case(
            name="ParametricCompetingRisks",
            fitters=(
                "surpyval.univariate.competing_risks.ParametricCompetingRisks",
            ),
            model_class=(
                "surpyval.univariate.competing_risks.ParametricCompetingRisks"
            ),
            interface=CAUSES,
            data=cr_data,
            fit=_fit(cr.ParametricCompetingRisks),
            # All-cause df and qf (WP2c): df == hf * sf, qf(ff(x)) == x.
            functions=("sf", "ff", "Hf", "hf", "df", "qf"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            rows=("x", "e", "n"),
            paths={"fit_from_df": pcr_from_df},
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
        )
    )

    def pcr_interval_data():
        # The same units, every third failure found at an inspection: in
        # the window (x - 1.5, x + 0.5], left censored where it would start
        # at or below 0. The causes are then fitted jointly.
        d = cr_data()
        x, e = d["x"], d["e"]
        found = (np.arange(x.size) % 3 == 0) & np.array(
            [v is not None for v in e]
        )
        lo, hi = x - 1.5, x + 0.5
        left = found & (lo <= 0)
        x2 = np.column_stack(
            [
                np.where(found & ~left, lo, np.where(left, hi, x)),
                np.where(found, hi, x),
            ]
        )
        c = np.where(
            found,
            np.where(left, -1, 2),
            np.where([v is None for v in e], 1, 0),
        )
        return {"x": x2, "c": c, "e": e, "n": d["n"]}

    def pcr_interval_from_df(d):
        df = pd.DataFrame(
            {
                "lo": d["x"][:, 0],
                "hi": d["x"][:, 1],
                "c": d["c"],
                "e": d["e"],
                "n": d["n"],
            }
        )
        return cr.ParametricCompetingRisks.fit_from_df(
            df, None, "e", c_col="c", n_col="n", xl_col="lo", xr_col="hi"
        )

    out.append(
        Case(
            name="ParametricCompetingRisks[interval]",
            fitters=(),
            model_class=(
                "surpyval.univariate.competing_risks.ParametricCompetingRisks"
            ),
            interface=CAUSES,
            data=pcr_interval_data,
            fit=_fit(cr.ParametricCompetingRisks),
            functions=("sf", "ff", "Hf", "hf", "df", "qf"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            rows=("x", "c", "e", "n"),
            paths={"fit_from_df": pcr_interval_from_df},
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            exclude={
                "derivatives": "the checks rebuild each cause's own "
                "likelihood, which the joint fit is not; the joint "
                "likelihood's derivatives are checked against finite "
                "differences in test_parametric_competing_risks_interval",
                "maximum": "the search there is a cause at a time; the "
                "joint fit's own verification (zero gradient, positive "
                "definite Hessian) is checked in "
                "test_parametric_competing_risks_interval",
            },
        )
    )

    def icr_from_df(d):
        df = pd.DataFrame(
            {
                "lo": d["x"][:, 0],
                "hi": d["x"][:, 1],
                "c": d["c"],
                "e": d["e"],
                "n": d["n"],
            }
        )
        return cr.CompetingRisks.fit_from_df(
            df, None, "e", c_col="c", n_col="n", xl_col="lo", xr_col="hi"
        )

    # CompetingRisks with interval-censored rows: the NPMLE route.
    out.append(
        Case(
            name="CompetingRisks[interval]",
            fitters=("surpyval.univariate.competing_risks.CompetingRisks",),
            model_class="surpyval.univariate.competing_risks.CompetingRisks",
            interface=CAUSES,
            data=pcr_interval_data,
            fit=_fit(cr.CompetingRisks),
            functions=("sf", "ff", "Hf"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            rows=("x", "c", "e", "n"),
            paths={"fit_from_df": icr_from_df},
            continuous=False,
            rtol=1e-7,
            exclude={
                "between_counts": "steps at the data's own times, which are "
                "not whole counts"
            },
        )
    )

    def cox_icr_data():
        # The interval-censored causes with a covariate.
        d = pcr_interval_data()
        d["Z"] = cr_data(True)["Z"]
        return d

    def cox_icr_from_df(d):
        df = pd.DataFrame(
            {
                "lo": d["x"][:, 0],
                "hi": d["x"][:, 1],
                "c": d["c"],
                "e": d["e"],
                "n": d["n"],
                "z0": d["Z"][:, 0],
            }
        )
        return sp.CoxPH.fit_from_df(
            df,
            xl_col="lo",
            xr_col="hi",
            Z_cols=["z0"],
            c_col="c",
            n_col="n",
            e_col="e",
        )

    out.append(
        Case(
            name="CoxPH[interval, causes]",
            fitters=(),
            model_class="surpyval.univariate.regression.CoxNPMLEModel",
            interface=CAUSES_REGRESSION,
            data=cox_icr_data,
            fit=_fit(sp.CoxPH),
            functions=("sf", "ff"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            Z=Z_CR,
            rows=("x", "Z", "c", "e", "n"),
            covariates="Z",
            paths={"fit_from_df": cox_icr_from_df},
            rtol=1e-6,
            coefficients=lambda m: m.betas,
            intercept=True,
        )
    )

    def cox_right_truncated_data():
        # Right-truncated exact times with no covariate (a zero column):
        # the NPMLE is the product-limit estimator in reversed time, with
        # its Wald bound (#1650). A unit is seen only if T <= R.
        T = [2.291, 2.114, 0.666, 1.684, 0.145, 0.556, 0.071, 3.612, 6.455]
        T += [7.201, 4.33, 8.163, 2.942, 4.157, 0.262, 0.393, 2.126, 1.082]
        T += [3.39, 1.213, 6.289, 0.806, 1.936, 0.311, 1.212, 0.258, 1.863]
        T += [7.781, 4.148, 5.964]
        R = [7.145, 7.025, 1.2, 1.72, 5.563, 6.623, 13.544, 7.429, 12.187]
        R += [8.565, 8.048, 10.914, 9.352, 12.741, 13.841, 1.83, 2.665]
        R += [3.088, 11.236, 11.217, 13.906, 13.998, 3.191, 10.334, 13.628]
        R += [2.454, 9.221, 13.659, 11.504, 9.468]
        # and five units not truncated (every row truncated would leave the
        # tail past the last truncation time undetermined, with a warning)
        T += [1.5, 3.3, 5.1, 6.8, 9.2]
        R += [np.inf] * 5
        n = len(T)
        return {
            "x": np.array(T),
            # (a zero column: aliased, so no coefficient is estimated)
            "Z": np.zeros((n, 1)),
            "c": np.zeros(n, dtype=int),
            # (a few counts above one, for the counts property)
            "n": np.where(np.arange(n) % 7 == 0, 2, 1),
            "tr": np.array(R),
        }

    def cox_right_truncated_from_df(d):
        df = pd.DataFrame(
            {
                "x": d["x"],
                "z0": d["Z"][:, 0],
                "c": d["c"],
                "n": d["n"],
                "tr": d["tr"],
            }
        )
        return sp.CoxPH.fit_from_df(
            df, x_col="x", Z_cols=["z0"], c_col="c", n_col="n", tr_col="tr"
        )

    out.append(
        Case(
            name="CoxPH[right-truncated]",
            fitters=(),
            model_class="surpyval.univariate.regression.CoxNPMLEModel",
            interface=REGRESSION,
            data=cox_right_truncated_data,
            fit=_fit(sp.CoxPH),
            functions=("sf", "ff", "Hf"),
            # (within the window: below the last event and the last
            # truncation time, where the curve is determined)
            x=np.array([0.2, 0.7, 1.5, 2.5, 3.5, 5.0, 6.0, 7.5]),
            Z=np.zeros((8, 1)),
            rows=("x", "Z", "c", "n", "tr"),
            times=("x", "tr"),
            covariates="Z",
            paths={"fit_from_df": cox_right_truncated_from_df},
            rtol=1e-6,
            coefficients=lambda m: m.betas,
            intercept=True,
            exclude={
                **{
                    key: "the only covariate is a zero column, aliased by "
                    "design: the Wald bound's regime has no estimated "
                    "coefficient (CoxPH[interval, causes] sweeps the "
                    "covariate properties)"
                    for key in ("aliasing", "aliasing_constant")
                },
                **{
                    key: "no parameter is estimated (the covariate is "
                    "aliased and the baseline is the NPMLE's increments), "
                    "so there is nothing to verify; the NPMLE is checked "
                    "against its closed form, the product-limit estimator "
                    "in reversed time, in test_cox_npmle_wald.py"
                    for key in (
                        "maximum",
                        "maximum[small-scale]",
                        "maximum[large-scale]",
                    )
                },
                "comparison": "no parameter is estimated (the covariate is "
                "aliased and the baseline is nonparametric), so its "
                "parameter count is 0",
            },
        )
    )
    for how in ("Cox", "Fine-Gray"):
        out.append(
            Case(
                name=f"CompetingRisksProportionalHazards[{how}]",
                fitters=(
                    (
                        "surpyval.univariate.competing_risks"
                        ".CompetingRisksProportionalHazards",
                    )
                    if how == "Cox"
                    else ()
                ),
                model_class=(
                    "surpyval.univariate.competing_risks"
                    ".CompetingRisksProportionalHazards"
                ),
                interface=CAUSES_REGRESSION,
                data=(
                    crph_entry_data
                    if how == "Cox"
                    else functools.partial(cr_data, True)
                ),
                fit=_fit(cr.CompetingRisksProportionalHazards, model=how),
                # The Fine-Gray form has no all-cause survival; its sf is a
                # cause's 1 - cif, reached through cif below.
                functions=("sf", "ff") if how == "Cox" else (),
                event_functions=("cif",),
                events=("a", "b"),
                x=X_CR,
                Z=Z_CR,
                rows=(
                    ("x", "Z", "e", "n", "tl")
                    if how == "Cox"
                    else ("x", "Z", "e", "n")
                ),
                times=("x", "tl") if how == "Cox" else ("x",),
                covariates="Z",
                paths={
                    "fit_from_df": functools.partial(crph_from_df, how=how)
                },
                rtol=1e-6,
                coefficients=lambda m: m.betas,
                intercept=True,
                exclude=(
                    {
                        "cif_sum": "Fine-Gray models each cause's "
                        "subdistribution separately; their CIFs need not "
                        "sum to one minus a survival"
                    }
                    if how == "Fine-Gray"
                    else {}
                ),
            )
        )

    def pcrr_from_df(d, formula=False):
        df = pd.DataFrame(
            {"x": d["x"], "e": d["e"], "n": d["n"], "z0": d["Z"][:, 0]}
        )
        covariates = {"formula": "z0"} if formula else {"Z_cols": ["z0"]}
        return cr.ParametricCompetingRisksRegression.fit_from_df(
            df, x_col="x", e_col="e", n_col="n", **covariates
        )

    out.append(
        Case(
            name="ParametricCompetingRisksRegression",
            fitters=(
                "surpyval.univariate.competing_risks"
                ".ParametricCompetingRisksRegression",
            ),
            model_class=(
                "surpyval.univariate.competing_risks"
                ".ParametricCompetingRisksRegression"
            ),
            interface=CAUSES_REGRESSION,
            data=functools.partial(cr_data, True),
            fit=_fit(cr.ParametricCompetingRisksRegression),
            # (qf(p, Z) is checked in the model's own tests: the suite's
            # quantile query has no covariate rows to pair with)
            functions=("sf", "ff", "Hf", "hf", "df"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            Z=Z_CR,
            rows=("x", "Z", "e", "n"),
            covariates="Z",
            paths={
                "fit_from_df": pcrr_from_df,
                "formula": functools.partial(pcrr_from_df, formula=True),
            },
            draw=lambda m, s: m.random(15, Z_CR[:2], random_state=s)[0]["x"],
            explicit_seed=True,
            # One row of coefficients per cause, as the cause-specific Cox
            # model's betas
            # (after each cause's Weibull alpha and beta)
            coefficients=lambda m: np.array(
                [
                    np.asarray(m.models[k].params, dtype=float)[2:]
                    for k in m.causes
                ]
            ),
            intercept=True,
        )
    )

    def pcrr_interval_data():
        # The same units and covariate, every third failure found at an
        # inspection, as in ParametricCompetingRisks[interval].
        return {**cr_data(True), **pcr_interval_data()}

    def pcrr_interval_from_df(d):
        df = pd.DataFrame(
            {
                "lo": d["x"][:, 0],
                "hi": d["x"][:, 1],
                "c": d["c"],
                "e": d["e"],
                "n": d["n"],
                "z0": d["Z"][:, 0],
            }
        )
        return cr.ParametricCompetingRisksRegression.fit_from_df(
            df,
            None,
            Z_cols=["z0"],
            e_col="e",
            c_col="c",
            n_col="n",
            xl_col="lo",
            xr_col="hi",
        )

    out.append(
        Case(
            name="ParametricCompetingRisksRegression[interval]",
            fitters=(),
            model_class=(
                "surpyval.univariate.competing_risks"
                ".ParametricCompetingRisksRegression"
            ),
            interface=CAUSES_REGRESSION,
            data=pcrr_interval_data,
            fit=_fit(cr.ParametricCompetingRisksRegression),
            functions=("sf", "ff", "Hf", "hf", "df"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            Z=Z_CR,
            rows=("x", "Z", "c", "e", "n"),
            covariates="Z",
            paths={"fit_from_df": pcrr_interval_from_df},
            draw=lambda m, s: m.random(15, Z_CR[:2], random_state=s)[0]["x"],
            explicit_seed=True,
            coefficients=lambda m: np.array(
                [
                    np.asarray(m.models[k].params, dtype=float)[2:]
                    for k in m.causes
                ]
            ),
            intercept=True,
            exclude={
                "derivatives": "the checks rebuild each cause's own "
                "likelihood, which the joint fit is not; the joint "
                "likelihood, its gradient and curvature are checked "
                "against numerical integration in "
                "test_parametric_competing_risks_regression_interval",
                "maximum": "the search there is a cause at a time; the "
                "joint fit's own maximum is checked in "
                "test_parametric_competing_risks_regression_interval",
            },
        )
    )
    out.append(
        Case(
            name="FineGray",
            fitters=("surpyval.univariate.competing_risks.FineGray",),
            model_class=(
                "surpyval.univariate.competing_risks.regression.fine_gray"
                ".FineGrayModel"
            ),
            interface=CAUSES_REGRESSION,
            data=functools.partial(cr_data, True),
            fit=_fit(cr.FineGray, event="a"),
            functions=("sf", "cif"),
            x=X_CR,
            Z=Z_CR,
            rows=("x", "Z", "e", "n"),
            covariates="Z",
            rtol=1e-6,
            coefficients=_beta,
            intercept=True,
            exclude={
                "cif_sum": "one cause of interest: sf is 1 - cif by "
                "definition, checked by sf_ff instead",
            },
        )
    )
    out.append(
        Case(
            name="FineGray[strata]",
            fitters=(),
            model_class=(
                "surpyval.univariate.competing_risks.regression.fine_gray"
                ".FineGrayModel"
            ),
            interface=CAUSES_REGRESSION,
            data=_fine_gray_strata_data,
            fit=_fit(cr.FineGray, event="a"),
            functions=("sf", "cif"),
            x=X_CR,
            Z=Z_CR,
            call_kwargs={"stratum": 1},
            rows=("x", "Z", "e", "n", "strata"),
            covariates="Z",
            labels=("strata",),
            rtol=1e-6,
            coefficients=_beta,
            intercept=True,
            exclude={
                "cif_sum": "one cause of interest: sf is 1 - cif by "
                "definition, checked by sf_ff instead",
            },
        )
    )
    out.append(
        Case(
            name="FineGray[cluster]",
            fitters=(),
            model_class=(
                "surpyval.univariate.competing_risks.regression.fine_gray"
                ".FineGrayModel"
            ),
            interface=CAUSES_REGRESSION,
            data=_fine_gray_cluster_data,
            fit=_fit(cr.FineGray, event="a"),
            functions=("sf", "cif"),
            x=X_CR,
            Z=Z_CR,
            rows=("x", "Z", "e", "n", "cluster"),
            covariates="Z",
            labels=("cluster",),
            rtol=1e-6,
            coefficients=_beta,
            intercept=True,
            exclude={
                "cif_sum": "one cause of interest: sf is 1 - cif by "
                "definition, checked by sf_ff instead",
            },
        )
    )
    out.append(
        Case(
            name="FineGray[tl]",
            fitters=(),
            model_class=(
                "surpyval.univariate.competing_risks.regression.fine_gray"
                ".FineGrayModel"
            ),
            interface=CAUSES_REGRESSION,
            data=_fine_gray_entry_data,
            fit=_fit(cr.FineGray, event="a"),
            functions=("sf", "cif"),
            x=X_CR,
            Z=Z_CR,
            rows=("x", "Z", "e", "n", "tl"),
            times=("x", "tl"),
            covariates="Z",
            rtol=1e-6,
            coefficients=_beta,
            intercept=True,
            exclude={
                "cif_sum": "one cause of interest: sf is 1 - cif by "
                "definition, checked by sf_ff instead",
            },
        )
    )
    return out


def _fine_gray_entry_data():
    """The Fine-Gray fixture with delayed entry: a third of the units
    from 0, the rest entering part of the way to their exit, many after
    others have left (the entries of ``CompetingRisks[tl]``)."""
    d = cr_data(True)
    share = np.tile([0.0, 0.3, 0.6], 8)[scramble(24)]
    d["tl"] = np.round(share * d["x"], 3)
    return d


def _fine_gray_strata_data():
    """The Fine-Gray fixture in two strata of 12 rows, each with events of
    both causes and censored rows."""
    d = cr_data(True)
    d["strata"] = np.repeat([0, 1], d["x"].size // 2)
    return d


def _fine_gray_cluster_data():
    """The Fine-Gray fixture in 12 clusters of two rows."""
    d = cr_data(True)
    d["cluster"] = np.repeat(np.arange(d["x"].size // 2), 2)
    return d


# ---------------------------------------------------------------------------
# Multi-state
# ---------------------------------------------------------------------------
_MS_STATES = ("healthy", "ill", "dead")


def _multistate():
    def frame(d):
        df = pd.DataFrame(
            {
                "x": d["x"],
                "e": d["e"],
                "state": d["state"],
                "tl": d["tl"],
                "n": d["n"],
            }
        )
        if "Z" in d:
            df["z0"] = d["Z"][:, 0]
        return df

    def ms_from_df(d):
        return ms.MultiState.fit_from_df(
            frame(d),
            "x",
            "e",
            "state",
            tl_col="tl",
            n_col="n",
            transitions=d["transitions"],
        )

    def msph_from_df(d, clock="forward"):
        return ms.MultiStateProportionalHazards.fit_from_df(
            frame(d),
            "x",
            ["z0"],
            "e",
            "state",
            tl_col="tl",
            n_col="n",
            transitions=d["transitions"],
            clock=clock,
        )

    # The covariate's effect shared by the two transitions into "dead",
    # whose baselines are also taken as proportional (one stratum, with an
    # indicator). The transitions are read from the data, so the case
    # follows its states when they are relabelled.
    def shared_options(d):
        into_dead = [tuple(d["transitions"][1]), tuple(d["transitions"][3])]
        return {"shared": {0: into_dead}, "proportional_baselines": into_dead}

    def msph_shared(d):
        return ms.MultiStateProportionalHazards.fit(
            **{**shared_options(d), **d}
        )

    def msph_shared_from_df(d):
        return ms.MultiStateProportionalHazards.fit_from_df(
            frame(d),
            "x",
            ["z0"],
            "e",
            "state",
            tl_col="tl",
            n_col="n",
            transitions=d["transitions"],
            **shared_options(d),
        )

    def pms_from_df(d, clock="forward"):
        return ms.ParametricMultiState.fit_from_df(
            frame(d),
            "x",
            "e",
            "state",
            tl_col="tl",
            n_col="n",
            transitions=d["transitions"],
            clock=clock,
        )

    def pmsr_from_df(d, clock="forward"):
        return ms.ParametricMultiStateRegression.fit_from_df(
            frame(d),
            "x",
            ["z0"],
            "e",
            "state",
            tl_col="tl",
            n_col="n",
            transitions=d["transitions"],
            clock=clock,
        )

    def from_data(cls, **opts):
        # fit(data): the spells as a SurpyvalData with states (s); a move
        # known only to lie between two times (x as [xl, xr]) is a row
        # with c = 2.
        def fit(d):
            x = np.asarray(d["x"], dtype=float)
            c = None
            if x.ndim == 2:
                c = np.where(
                    x[:, 0] < x[:, 1],
                    2,
                    np.array([v is None for v in d["e"]], dtype=int),
                )
            data = sp.SurpyvalData(
                x, c=c, n=d["n"], tl=d["tl"], e=d["e"], s=d["state"],
                Z=d.get("Z"),
            )  # fmt: skip
            return cls.fit(data, transitions=d["transitions"], **opts)

        return fit

    def interval_from_df(cls, Z=False, **opts):
        # fit_from_df with x_col as the two columns [xl, xr]
        def fit(d):
            x = np.asarray(d["x"], dtype=float)
            df = frame({**d, "x": x[:, 1]})
            df["xl"], df["xr"] = x[:, 0], x[:, 1]
            cols = (["xl", "xr"], ["z0"]) if Z else (["xl", "xr"],)
            return cls.fit_from_df(
                df,
                *cols,
                "e",
                "state",
                tl_col="tl",
                n_col="n",
                transitions=d["transitions"],
                **opts,
            )

        return fit

    def truncated_from_df(d):
        df = frame(d)
        df["i"], df["tr"] = d["i"], d["tr"]
        return ms.ParametricMultiState.fit_from_df(
            df,
            "x",
            "e",
            "state",
            tl_col="tl",
            i_col="i",
            n_col="n",
            transitions=d["transitions"],
            dist=sp.Exponential,
            tr_col="tr",
        )

    def truncated_from_data(d):
        data = sp.SurpyvalData(
            d["x"], n=d["n"], tl=d["tl"], tr=d["tr"], e=d["e"],
            s=d["state"], i=d["i"],
        )  # fmt: skip
        return ms.ParametricMultiState.fit(
            data, transitions=d["transitions"], dist=sp.Exponential
        )

    exact = "an exact (Aalen-Johansen) estimate of the spells"
    return [
        Case(
            name="MultiState",
            fitters=("surpyval.multistate.MultiState",),
            model_class="surpyval.multistate.MultiState",
            interface=STATES,
            data=ms_data,
            fit=_fit(ms.MultiState),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MS,
            rows=("x", "e", "state", "tl", "n"),
            times=("x", "tl"),
            paths={
                "fit_from_df": ms_from_df,
                "fit(data)": from_data(ms.MultiState),
            },
            rtol=1e-9,
            exclude={"convergence": exact},
        ),
        Case(
            name="MultiStateProportionalHazards",
            fitters=("surpyval.multistate.MultiStateProportionalHazards",),
            model_class="surpyval.multistate.MultiStateProportionalHazards",
            interface=STATES_REGRESSION,
            data=functools.partial(ms_data, True),
            fit=_fit(ms.MultiStateProportionalHazards),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MSR,
            Z=Z_MS,
            rows=("x", "Z", "e", "state", "tl", "n"),
            times=("x", "tl"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={
                "fit_from_df": msph_from_df,
                "fit(data)": from_data(ms.MultiStateProportionalHazards),
            },
            rtol=1e-6,
            coefficients=lambda m: m.betas,
            intercept=True,
        ),
        # The semi-Markov Cox model: each transition's hazard a function
        # of the time spent in its state, the probabilities exact sums
        # over the times each state is entered at.
        Case(
            name="MultiStateProportionalHazards[reset]",
            fitters=("surpyval.multistate.MultiStateProportionalHazards",),
            model_class="surpyval.multistate.MultiStateProportionalHazards",
            interface=STATES_REGRESSION,
            data=functools.partial(ms_data, True),
            fit=_fit(ms.MultiStateProportionalHazards, clock="reset"),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MSR,
            Z=Z_MS,
            rows=("x", "Z", "e", "state", "tl", "n"),
            times=("x", "tl"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={
                "fit_from_df": functools.partial(msph_from_df, clock="reset"),
                "fit(data)": from_data(
                    ms.MultiStateProportionalHazards, clock="reset"
                ),
            },
            rtol=1e-6,
            coefficients=lambda m: m.betas,
            intercept=True,
        ),
        Case(
            name="MultiStateProportionalHazards[shared]",
            fitters=(),
            model_class="surpyval.multistate.MultiStateProportionalHazards",
            interface=STATES_REGRESSION,
            data=functools.partial(ms_data, True),
            fit=msph_shared,
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MSR,
            Z=Z_MS,
            rows=("x", "Z", "e", "state", "tl", "n"),
            times=("x", "tl"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={"fit_from_df": msph_shared_from_df},
            rtol=1e-6,
            coefficients=lambda m: m.betas,
            intercept=True,
            exclude=dict.fromkeys(
                ("aliasing", "aliasing_constant"),
                "a copy of a covariate shared by some transitions only is "
                "aliased in one combination of its per-transition "
                "coefficients (the shared column is their sum), not in all "
                "of them; a constant on the two proportional baselines is "
                "aliased with their indicator. The unshared case checks the "
                "aliasing itself",
            ),
        ),
        Case(
            name="ParametricMultiState",
            fitters=("surpyval.multistate.ParametricMultiState",),
            model_class="surpyval.multistate.ParametricMultiState",
            interface=STATES,
            data=ms_data,
            fit=_fit(ms.ParametricMultiState),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MS,
            rows=("x", "e", "state", "tl", "n"),
            times=("x", "tl"),
            paths={
                "fit_from_df": pms_from_df,
                "fit(data)": from_data(ms.ParametricMultiState),
            },
            exclude={
                "convergence": "each transition is fitted by its "
                "distribution's own univariate fit, whose starved fits the "
                "Parametric cases check; the model adds no search of its "
                "own and takes no init"
            },
        ),
        Case(
            name="ParametricMultiStateRegression",
            fitters=("surpyval.multistate.ParametricMultiStateRegression",),
            model_class="surpyval.multistate.ParametricMultiStateRegression",
            interface=STATES_REGRESSION,
            data=functools.partial(ms_data, True),
            fit=_fit(ms.ParametricMultiStateRegression),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MSR,
            Z=Z_MS,
            rows=("x", "Z", "e", "state", "tl", "n"),
            times=("x", "tl"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={
                "fit_from_df": pmsr_from_df,
                "fit(data)": from_data(ms.ParametricMultiStateRegression),
            },
            coefficients=lambda m: m.betas,
            intercept=True,
        ),
        # The semi-Markov models: each transition's hazard a function of
        # the time spent in its state, the probabilities by convolution.
        Case(
            name="ParametricMultiState[reset]",
            fitters=("surpyval.multistate.ParametricMultiState",),
            model_class="surpyval.multistate.ParametricMultiState",
            interface=STATES,
            data=ms_data,
            fit=_fit(ms.ParametricMultiState, clock="reset"),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MS,
            rows=("x", "e", "state", "tl", "n"),
            times=("x", "tl"),
            paths={
                "fit_from_df": functools.partial(pms_from_df, clock="reset")
            },
            exclude={
                "convergence": "each transition is fitted by its "
                "distribution's own univariate fit, whose starved fits the "
                "Parametric cases check; the model adds no search of its "
                "own and takes no init"
            },
        ),
        Case(
            name="ParametricMultiStateRegression[reset]",
            fitters=("surpyval.multistate.ParametricMultiStateRegression",),
            model_class="surpyval.multistate.ParametricMultiStateRegression",
            interface=STATES_REGRESSION,
            data=functools.partial(ms_data, True),
            fit=_fit(ms.ParametricMultiStateRegression, clock="reset"),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MSR,
            Z=Z_MS,
            rows=("x", "Z", "e", "state", "tl", "n"),
            times=("x", "tl"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={
                "fit_from_df": functools.partial(pmsr_from_df, clock="reset")
            },
            coefficients=lambda m: m.betas,
            intercept=True,
        ),
        # Moves known only to lie between two times (x as [xl, xr]): the
        # transitions fitted jointly, the move's time integrated out.
        # Exponential hazards: ten units are too few for two parameters a
        # transition once five moves are blurred.
        Case(
            name="ParametricMultiState[interval]",
            fitters=("surpyval.multistate.ParametricMultiState",),
            model_class="surpyval.multistate.ParametricMultiState",
            interface=STATES,
            data=ms_interval_data,
            fit=_fit(ms.ParametricMultiState, dist=sp.Exponential),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MS,
            rows=("x", "e", "state", "tl", "n"),
            times=("x", "tl"),
            paths={
                "fit_from_df": interval_from_df(
                    ms.ParametricMultiState, dist=sp.Exponential
                ),
                "fit(data)": from_data(
                    ms.ParametricMultiState, dist=sp.Exponential
                ),
            },
            exclude={
                "convergence": "the joint search starts from the "
                "transitions' fits to the intervals' middles and takes no "
                "init or iteration limit to starve; a search that ends "
                "short is checked by 'maximum'"
            },
        ),
        # Units seen only because they were dead by a cut-off (right
        # truncation): every transition fitted at once, each truncated
        # unit's likelihood divided by its chance of dying by then.
        Case(
            name="ParametricMultiState[truncated]",
            fitters=("surpyval.multistate.ParametricMultiState",),
            model_class="surpyval.multistate.ParametricMultiState",
            interface=STATES,
            data=ms_truncated_data,
            fit=_fit(ms.ParametricMultiState, dist=sp.Exponential),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MS,
            rows=("x", "e", "state", "tl", "n", "i", "tr"),
            times=("x", "tl", "tr"),
            paths={
                "fit_from_df": truncated_from_df,
                "fit(data)": truncated_from_data,
            },
            exclude={
                "convergence": "the joint search starts from the "
                "transitions' own fits (ignoring the truncation) and takes "
                "no init or iteration limit to starve; a search that ends "
                "short is checked by 'maximum'",
                "counts": "a row repeated keeps its unit (i), so the copies "
                "overlap in time; truncation is by unit and needs i. The "
                "untruncated case checks counts",
            },
        ),
        Case(
            name="ParametricMultiStateRegression[interval]",
            fitters=("surpyval.multistate.ParametricMultiStateRegression",),
            model_class="surpyval.multistate.ParametricMultiStateRegression",
            interface=STATES_REGRESSION,
            data=functools.partial(ms_interval_data, True),
            fit=_fit(
                ms.ParametricMultiStateRegression, model=sp.ExponentialPH
            ),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_MSR,
            Z=Z_MS,
            rows=("x", "Z", "e", "state", "tl", "n"),
            times=("x", "tl"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={
                "fit_from_df": interval_from_df(
                    ms.ParametricMultiStateRegression,
                    Z=True,
                    model=sp.ExponentialPH,
                ),
                "fit(data)": from_data(
                    ms.ParametricMultiStateRegression, model=sp.ExponentialPH
                ),
            },
            coefficients=lambda m: m.betas,
            intercept=True,
            exclude={
                "convergence": "the joint search starts from the "
                "transitions' fits to the intervals' middles and takes no "
                "init or iteration limit to starve; a search that ends "
                "short is checked by 'maximum'"
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Multi-state, states seen at visits (panel data)
# ---------------------------------------------------------------------------
_PANEL_EXCLUDE = {
    "counts": "the rows are visits of units, and a visit repeated is a "
    "unit seen twice at one time (refused); the model takes no counts",
    "convergence": "the search starts from the data's crude rates and "
    "takes no init or iteration limit to starve; a search that ends "
    "short is checked by 'maximum'",
}


def _panel_multistate():
    def frame(d):
        df = pd.DataFrame({"x": d["x"], "s": d["s"], "i": d["i"]})
        if "Z" in d:
            df["z0"] = d["Z"][:, 0]
        return df

    def options(d):
        keys = ("transitions", "censored", "exact_entry")
        hidden = (
            "misclassification",
            "initial_probabilities",
            "misclassification_covariates",
            "initial_covariates",
        )
        return {k: d[k] for k in keys + hidden if k in d}

    def parametric_from_df(d):
        return ms.ParametricPanelMultiState.fit_from_df(
            frame(d), "x", "s", "i", dist=sp.Exponential, **options(d)
        )

    def parametric_reg_from_df(d):
        return ms.ParametricPanelMultiStateRegression.fit_from_df(
            frame(d), "x", ["z0"], "s", "i", model=sp.ExponentialPH,
            **options(d),
        )  # fmt: skip

    def from_df(d):
        return ms.PanelMultiState.fit_from_df(
            frame(d), "x", "s", "i", **options(d)
        )

    def reg_from_df(d):
        return ms.PanelMultiStateRegression.fit_from_df(
            frame(d), "x", ["z0"], "s", "i", **options(d)
        )

    return [
        Case(
            name="PanelMultiState",
            fitters=("surpyval.multistate.PanelMultiState",),
            model_class="surpyval.multistate.PanelMultiState",
            interface=STATES,
            data=panel_data,
            fit=_fit(ms.PanelMultiState),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_PANEL,
            rows=("x", "s", "i"),
            times=("x",),
            paths={"fit_from_df": from_df},
            exclude=_PANEL_EXCLUDE,
        ),
        Case(
            name="PanelMultiStateRegression",
            fitters=("surpyval.multistate.PanelMultiStateRegression",),
            model_class="surpyval.multistate.PanelMultiStateRegression",
            interface=STATES_REGRESSION,
            data=functools.partial(panel_data, True),
            fit=_fit(ms.PanelMultiStateRegression),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_PANEL,
            Z=Z_MS[: X_PANEL.size],
            rows=("x", "Z", "s", "i"),
            times=("x",),
            covariates="Z",
            drops_missing_covariate=False,
            paths={"fit_from_df": reg_from_df},
            coefficients=lambda m: m.betas,
            intercept=True,
            exclude=_PANEL_EXCLUDE,
        ),
        # Misclassified states (a hidden Markov model): one
        # misclassification probability estimated and one held, the first
        # states' probabilities estimated; a death is timed exactly and a
        # censoring code states the true state.
        Case(
            name="PanelMultiState[misclassification]",
            fitters=("surpyval.multistate.PanelMultiState",),
            model_class="surpyval.multistate.PanelMultiState",
            interface=STATES,
            data=panel_misclassified_data,
            fit=_fit(ms.PanelMultiState),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_PANEL,
            rows=("x", "s", "i"),
            times=("x",),
            paths={"fit_from_df": from_df},
            exclude=_PANEL_EXCLUDE,
        ),
        Case(
            name="PanelMultiStateRegression[misclassification]",
            fitters=("surpyval.multistate.PanelMultiStateRegression",),
            model_class="surpyval.multistate.PanelMultiStateRegression",
            interface=STATES_REGRESSION,
            data=functools.partial(panel_misclassified_data, True),
            fit=_fit(ms.PanelMultiStateRegression),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_PANEL,
            Z=Z_MS[: X_PANEL.size],
            rows=("x", "Z", "s", "i"),
            times=("x",),
            covariates="Z",
            drops_missing_covariate=False,
            paths={"fit_from_df": reg_from_df},
            coefficients=lambda m: m.betas,
            intercept=True,
            exclude=_PANEL_EXCLUDE,
        ),
        # The same, the covariate acting on the estimated misclassification
        # and initial probabilities as well as on the intensities.
        Case(
            name="PanelMultiStateRegression[misclassification_covariates]",
            fitters=("surpyval.multistate.PanelMultiStateRegression",),
            model_class="surpyval.multistate.PanelMultiStateRegression",
            interface=STATES_REGRESSION,
            data=functools.partial(panel_misclassified_data, True, True),
            fit=_fit(ms.PanelMultiStateRegression),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_PANEL,
            Z=Z_MS[: X_PANEL.size],
            rows=("x", "Z", "s", "i"),
            times=("x",),
            covariates="Z",
            drops_missing_covariate=False,
            paths={"fit_from_df": reg_from_df},
            coefficients=lambda m: m.betas,
            intercept=True,
            exclude=_PANEL_EXCLUDE,
        ),
        # A distribution per transition fitted to the visits (exponential
        # here: fourteen units are too few for two parameters a
        # transition; the Weibull fits are checked in the model's tests).
        Case(
            name="ParametricPanelMultiState",
            fitters=("surpyval.multistate.ParametricPanelMultiState",),
            model_class="surpyval.multistate.ParametricPanelMultiState",
            interface=STATES,
            data=panel_data,
            fit=_fit(ms.ParametricPanelMultiState, dist=sp.Exponential),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_PANEL,
            rows=("x", "s", "i"),
            times=("x",),
            paths={"fit_from_df": parametric_from_df},
            exclude={
                **_PANEL_EXCLUDE,
                "convergence": "the search starts from a time-homogeneous "
                "Markov fit and takes no init or iteration limit to starve; "
                "a search that ends short is checked by 'maximum'",
            },
        ),
        # A regression per transition fitted to the visits, the covariates
        # of a visit holding until the next (ExponentialPH, as above).
        Case(
            name="ParametricPanelMultiStateRegression",
            fitters=(
                "surpyval.multistate.ParametricPanelMultiStateRegression",
            ),
            model_class=(
                "surpyval.multistate.ParametricPanelMultiStateRegression"
            ),
            interface=STATES_REGRESSION,
            data=functools.partial(panel_data, True),
            fit=_fit(
                ms.ParametricPanelMultiStateRegression, model=sp.ExponentialPH
            ),
            functions=(),
            event_functions=("occupancy",),
            events=_MS_STATES,
            x=X_PANEL,
            Z=Z_MS[: X_PANEL.size],
            rows=("x", "Z", "s", "i"),
            times=("x",),
            covariates="Z",
            drops_missing_covariate=False,
            paths={"fit_from_df": parametric_reg_from_df},
            coefficients=lambda m: m.betas,
            intercept=True,
            exclude={
                **_PANEL_EXCLUDE,
                "convergence": "the search starts from a time-homogeneous "
                "Markov fit with covariates and takes no init or iteration "
                "limit to starve; a search that ends short is checked by "
                "'maximum'",
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Recurrent events
# ---------------------------------------------------------------------------
def _recurrent_data_path(fitter, **fixed):
    def run(d):
        data = handle_xicn(d["x"], d["i"], d["c"], d["n"])
        return fitter.fit(data, **fixed)

    return run


def _renewal_from_params_path(fitter, **fixed):
    """The fit's parameters and restoration given back to ``from_params``
    (with the fit's memory or Kijima type)."""

    def run(d):
        fitted = fitter.fit(**d, **fixed)
        return fitter.from_params(
            fitted.to_dict()["params"],
            fitted.to_dict()["restoration"],
            **fixed,
        )

    return run


def _renewal_regression_from_params_path(fitter, **fixed):
    """The fit's parameters, coefficients and restoration given back to
    ``from_params`` (with the fit's memory or Kijima type)."""

    def run(d):
        fitted = fitter.fit(**d, **fixed)
        return fitter.from_params(
            fitted.model.params, fitted.coeffs, fitted.restoration, **fixed
        )

    return run


def _recurrent_tvc_path(fitter, marks=False):
    """The fixture's event rows as start-stop rows, each from the item's
    previous row (0 for its first) with the item's covariates, fitted by
    ``fit_tvc``: the time-fixed data in the time-varying layout (with the
    event type of each row where ``marks``)."""

    def run(d):
        x, i = np.asarray(d["x"], dtype=float), np.asarray(d["i"])
        xl = np.zeros_like(x)
        for item in np.unique(i):
            rows = np.flatnonzero(i == item)
            rows = rows[np.argsort(x[rows], kind="stable")]
            xl[rows[1:]] = x[rows[:-1]]
        extra = {"e": d["e"]} if marks else {}
        return fitter.fit_tvc(i, xl, x, d["c"], d["Z"], d["n"], **extra)

    return run


def _recurrent_cox_tvc_path(fitter, **kw):
    """The fixture's rows as start-stop rows, each from the item's
    previous row (0 for its first), fitted by ``fit_tvc``."""

    def run(d):
        x, i = np.asarray(d["x"], dtype=float), np.asarray(d["i"])
        xl = np.zeros_like(x)
        for item in np.unique(i):
            rows = np.flatnonzero(i == item)
            rows = rows[np.argsort(x[rows], kind="stable")]
            xl[rows[1:]] = x[rows[:-1]]
        return fitter.fit_tvc(i, xl, x, d["c"], d["Z"], **kw)

    return run


def _counting_draw(m, s):
    return m.count_terminated_simulation(3, items=2, random_state=s)


def _timed_draw(m, s):
    # For a falling intensity (the CoxLewis fixture: beta = -0.021, so
    # cif(inf) = 6.04), which count termination refuses (#386).
    return m.time_terminated_simulation(60.0, items=2, random_state=s)


# The software reliability growth models, fitted to data with growth
_GROWTH: tuple[str, ...] = (
    "GoelOkumoto",
    "YamadaDelayedS",
    "InflectionS",
    "MusaOkumoto",
)
_GROWTH += ("RayleighDefects",)
_LEVELS_OFF: tuple[str, ...] = (
    "CoxLewis",
    "GoelOkumoto",
    "YamadaDelayedS",
    "InflectionS",
)
_LEVELS_OFF += ("RayleighDefects",)
# A growth model on another clock: testing effort that eased off (hours
# in each third of the test), and a detection rate that changed at 20
_ON_A_CLOCK = {
    "EffortClock": lambda: rc.EffortClock(
        rc.GoelOkumoto, ([20.0, 40.0, 60.0], [200.0, 240.0, 160.0])
    ),
    "ChangePoint": lambda: rc.ChangePoint(rc.GoelOkumoto, tau=20.0),
}
_GROWTH += tuple(_ON_A_CLOCK)
#: The processes that are not an instance ready to fit, made to be fitted
_MADE = {**_ON_A_CLOCK, "SplineNHPP": lambda: rc.SplineNHPP(knots=1)}
_INTENSITIES: tuple[str, ...] = ("HPP", "CrowAMSAA", "Duane", "CoxLewis")
_INTENSITIES += ("SplineNHPP", *_GROWTH)
_LEVELS_OFF += tuple(_ON_A_CLOCK)


def _recurrent():
    out = []
    for name in _INTENSITIES:
        fitter = _MADE.get(name, lambda: getattr(rc, name))()
        paths = {"fit(data)": _recurrent_data_path(fitter)}
        # (the fitted model's process: a spline's knots are the fit's)
        paths["from_params"] = lambda d, f=fitter: (
            lambda m: m.dist.from_params(m.params)
        )(f.fit(**d))
        out.append(
            Case(
                name=name,
                fitters=(f"surpyval.recurrent.{name}",),
                model_class=(
                    "surpyval.recurrent.parametric.parametric_recurrence"
                    ".ParametricRecurrenceModel"
                ),
                interface=COUNTING,
                data=growth_data if name in _GROWTH else recurrent_data,
                fit=_fit(fitter),
                functions=("cif", "iif"),
                x=X_REC,
                rows=("x", "i", "c", "n"),
                paths=paths,
                # A finite number of faults in all, as a falling
                # Cox-Lewis intensity has: drawn to a time.
                draw=_timed_draw if name in _LEVELS_OFF else _counting_draw,
                explicit_seed=True,
                exclude=(
                    {
                        "units": "the clock is fixed times (the effort "
                        "table's periods, tau) in the fit's unit, which "
                        "the property cannot rescale; test_clocks.py "
                        "rescales both"
                    }
                    if name in _ON_A_CLOCK
                    else {}
                ),
            )
        )
    out.append(
        Case(
            name="JelinskiMoranda",
            fitters=("surpyval.recurrent.JelinskiMoranda",),
            model_class="surpyval.recurrent.JelinskiMorandaModel",
            interface=COUNTING,
            data=campaign_data,
            fit=_fit(rc.JelinskiMoranda),
            functions=("cif", "iif"),
            x=X_REC,
            rows=("x", "c"),
            paths={
                "fit_from_df": lambda d: rc.JelinskiMoranda.fit_from_df(
                    pd.DataFrame(d), x_col="x", c_col="c"
                )
            },
            exclude={
                "convergence": "no search to starve: the number of faults "
                "is the best whole number, found exactly, and the rate is "
                "in closed form"
            },
            rtol=1e-9,
        )
    )
    out.append(
        Case(
            name="LittlewoodVerrall",
            fitters=("surpyval.recurrent.LittlewoodVerrall",),
            model_class="surpyval.recurrent.LittlewoodVerrallModel",
            interface=COUNTING,
            data=scattered_campaign_data,
            fit=_fit(rc.LittlewoodVerrall),
            # (of the time ahead of the last failure, not of the age)
            functions=("next_failure_sf",),
            # Gaps with no scatter at all: no finite alpha (refused)
            starve=lambda d: rc.LittlewoodVerrall.fit(
                np.cumsum(5.0 + np.arange(30.0))
            ),
            x=X_REC,
            rows=("x", "c"),
            paths={
                "fit_from_df": lambda d: rc.LittlewoodVerrall.fit_from_df(
                    pd.DataFrame(d), x_col="x", c_col="c"
                )
            },
        )
    )
    out.append(
        Case(
            name="NonParametricCounting",
            fitters=("surpyval.recurrent.NonParametricCounting",),
            model_class="surpyval.recurrent.NonParametricCounting",
            interface=COUNTING,
            data=recurrent_data,
            fit=_fit(rc.NonParametricCounting),
            functions=("mcf",),
            x=X_REC,
            rows=("x", "i", "c", "n"),
            paths={
                "fit(data)": _recurrent_data_path(rc.NonParametricCounting)
            },
            rtol=1e-9,
        )
    )
    for name in ("ProportionalIntensityHPP", "ProportionalIntensityNHPP"):
        fitter = getattr(rc, name)
        out.append(
            Case(
                name=name,
                fitters=(f"surpyval.recurrent.{name}",),
                model_class=(
                    "surpyval.recurrent.regression.proportional_intensity"
                    ".ProportionalIntensityModel"
                ),
                interface=COUNTING_REGRESSION,
                data=functools.partial(recurrent_data, True),
                fit=_fit(fitter),
                functions=("cif", "iif"),
                x=X_REC,
                Z=Z_REC,
                # fit_tvc with one covariate value per item is fit
                paths={"fit_tvc": _recurrent_tvc_path(fitter)},
                rows=("x", "Z", "i", "c", "n"),
                covariates="Z",
                drops_missing_covariate=False,
                coefficients=lambda m: m.coeffs,
                # The baseline rate (HPP) or the Duane scale b absorbs a
                # constant.
                intercept=True,
                draw=lambda m, s: m.count_terminated_simulation(
                    3, items=2, random_state=s, Z=[0.5]
                ),
                explicit_seed=True,
            )
        )
    # Imperfect repair with covariates.
    for name, kw in (
        ("ProportionalIntensityRenewal", {}),
        ("ProportionalIntensityRenewal", {"kijima": "ii"}),
        ("ProportionalIntensityARA", {"m": 1}),
        ("ProportionalIntensityARI", {"m": 1}),
        ("ProportionalIntensityG1Renewal", {}),
    ):
        fitter = getattr(rc, name)
        label = name + ("[kijima ii]" if "kijima" in kw else "")
        out.append(
            Case(
                name=label,
                fitters=(
                    (f"surpyval.recurrent.{name}",) if "[" not in label else ()
                ),
                model_class="surpyval.recurrent.RenewalRegressionModel",
                interface=COUNTING_REGRESSION,
                data=functools.partial(recurrent_data, True),
                fit=_fit(fitter, **kw),
                # The MCF is simulated; a fixed seed makes it a function.
                functions=("mcf",),
                call_kwargs={"items": 30, "random_state": 1},
                x=X_REC,
                Z=Z_REC,
                rows=("x", "Z", "i", "c", "n"),
                covariates="Z",
                drops_missing_covariate=False,
                coefficients=lambda m: m.coeffs,
                # The baseline's scale absorbs a constant.
                intercept=True,
                paths={
                    "from_params": _renewal_regression_from_params_path(
                        fitter, **kw
                    )
                },
                draw=lambda m, s: m.mcf(X_REC, [0.5], items=5, random_state=s),
                exclude={
                    "row_independence": "the MCF is simulated to the longest "
                    "time asked for, so the draws of a time alone are others "
                    "(as the plain renewal models'); "
                    "recurrent/test_renewal_regression.py checks the pairing"
                },
                explicit_seed=True,
                slow=REFIT_PROPERTIES,
            )
        )
    # The semi-parametric recurrent-event regressions: Cox fits of a
    # layout of each item's rows, with a robust covariance by item.
    recurrent_cox = (
        ("AndersenGill", "AndersenGill", {}, {}),
        ("PrenticeWilliamsPeterson", "PrenticeWilliamsPeterson", {}, {}),
        (
            "PrenticeWilliamsPeterson[gap]",
            "PrenticeWilliamsPeterson",
            {"time_scale": "gap"},
            {},
        ),
        ("WeiLinWeissfeld", "WeiLinWeissfeld", {}, {}),
    )
    for label, name, kw, _ in recurrent_cox:
        fitter = getattr(rc, name)
        stratified = name != "AndersenGill"
        paths = {}
        if name != "WeiLinWeissfeld":
            # fit_tvc with the item's covariates on every row is fit
            paths["fit_tvc"] = _recurrent_cox_tvc_path(fitter, **kw)
        out.append(
            Case(
                name=label,
                fitters=(
                    (f"surpyval.recurrent.{name}",) if "[" not in label else ()
                ),
                model_class=(
                    "surpyval.recurrent.regression.recurrent_cox"
                    ".RecurrentCoxModel"
                ),
                interface=COUNTING_REGRESSION,
                data=functools.partial(recurrent_data, True),
                fit=_fit(fitter, **kw),
                functions=("cif",),
                call_kwargs={"stratum": 2} if stratified else {},
                x=X_REC,
                Z=Z_REC,
                paths=paths,
                rows=("x", "Z", "i", "c", "n"),
                covariates="Z",
                drops_missing_covariate=False,
                coefficients=lambda m: m.params,
                # The unspecified baseline absorbs a constant.
                intercept=True,
                rtol=1e-6,
                # Event histories from the step baseline; the marginal
                # model draws none (it refuses, naming the others).
                draw=(
                    None
                    if name == "WeiLinWeissfeld"
                    else lambda m, s: m.time_terminated_simulation_data(
                        60.0, [1.0], items=4, random_state=s
                    ).x
                ),
                explicit_seed=name != "WeiLinWeissfeld",
            )
        )
    # The Andersen-Gill model with a frailty, each item its own cluster
    fitter = rc.RecurrentCoxFrailty
    for label, family in (("", "gamma"), ("[lognormal]", "lognormal")):
        out.append(
            Case(
                name=f"RecurrentCoxFrailty{label}",
                fitters=(
                    ()
                    if label
                    else ("surpyval.recurrent.RecurrentCoxFrailty",)
                ),
                model_class=(
                    "surpyval.recurrent.regression.recurrent_cox_frailty"
                    ".RecurrentCoxFrailtyModel"
                ),
                interface=COUNTING_REGRESSION,
                data=functools.partial(frailty_recurrent_data, True),
                fit=_fit(fitter, family=family),
                functions=("cif",),
                x=X_REC,
                Z=Z_REC,
                paths={
                    "fit_tvc": _recurrent_cox_tvc_path(fitter, family=family)
                },
                rows=("x", "Z", "i", "c", "n"),
                covariates="Z",
                drops_missing_covariate=False,
                coefficients=lambda m: m.beta,
                # The unspecified baseline absorbs a constant.
                intercept=True,
                rtol=1e-6,
            )
        )
    renewals = (
        ("GeneralizedRenewal", {}),
        ("GeneralizedRenewal", {"kijima": "ii"}),
        ("GeneralizedOneRenewal", {}),
        ("ARA", {"m": 1}),
        ("ARI", {"m": 1}),
    )
    for name, kw in renewals:
        fitter = getattr(rc, name)
        label = name + ("[kijima ii]" if kw.get("kijima") == "ii" else "")
        out.append(
            Case(
                name=label,
                fitters=(
                    (f"surpyval.recurrent.{name}",) if "[" not in label else ()
                ),
                model_class="surpyval.recurrent.RenewalModel",
                interface=COUNTING,
                data=recurrent_data,
                fit=_fit(fitter, **kw),
                # The MCF is simulated; a fixed seed makes it a function.
                functions=("mcf",),
                call_kwargs={"items": 30, "random_state": 1},
                x=X_REC,
                rows=("x", "i", "c", "n"),
                paths={
                    "fit(data)": _recurrent_data_path(fitter, **kw),
                    "from_params": _renewal_from_params_path(fitter, **kw),
                },
                draw=lambda m, s: m.mcf(X_REC, items=5, random_state=s),
                explicit_seed=True,
                slow=REFIT_PROPERTIES,
            )
        )
    out.append(
        Case(
            name="CauseSpecificMCF",
            fitters=("surpyval.recurrent.CauseSpecificMCF",),
            model_class="surpyval.recurrent.CauseSpecificMCF",
            interface=COUNTING_CAUSES,
            data=functools.partial(recurrent_data, False, True),
            fit=_fit(rc.CauseSpecificMCF),
            functions=(),
            event_functions=("mcf",),
            events=("a", "b"),
            x=X_REC,
            rows=("x", "i", "c", "n", "e"),
            rtol=1e-9,
        )
    )
    out.append(
        Case(
            name="CauseSpecificNHPP",
            fitters=("surpyval.recurrent.CauseSpecificNHPP",),
            model_class="surpyval.recurrent.CauseSpecificNHPP",
            interface=COUNTING_CAUSES,
            data=functools.partial(recurrent_data, False, True),
            fit=_fit(rc.CauseSpecificNHPP),
            functions=(),
            event_functions=("cif", "iif"),
            events=("a", "b"),
            x=X_REC,
            rows=("x", "i", "c", "n", "e"),
        )
    )
    # Every cause an HPP: the exact (Garwood) bounds of each cause's
    # cif, iif and mtbf (#1670); recurrent_data is time terminated.
    out.append(
        Case(
            name="CauseSpecificNHPP[HPP]",
            fitters=(),
            model_class="surpyval.recurrent.CauseSpecificNHPP",
            interface=COUNTING_CAUSES,
            data=functools.partial(recurrent_data, False, True),
            fit=_fit(rc.CauseSpecificNHPP, dist=rc.HPP),
            functions=(),
            event_functions=("cif", "iif"),
            events=("a", "b"),
            x=X_REC,
            rows=("x", "i", "c", "n", "e"),
        )
    )
    out.append(
        Case(
            name="CauseSpecificProportionalIntensity",
            fitters=("surpyval.recurrent.CauseSpecificProportionalIntensity",),
            model_class=(
                "surpyval.recurrent.CauseSpecificProportionalIntensity"
            ),
            # cif(x, Z, event) per cause; total_cif(x, Z) over the causes
            interface=COUNTING_REGRESSION,
            data=functools.partial(recurrent_data, True, True),
            fit=_fit(rc.CauseSpecificProportionalIntensity),
            functions=("total_cif", "total_iif"),
            event_functions=("cif", "iif"),
            events=("a", "b"),
            x=X_REC,
            Z=Z_REC,
            # fit_tvc with one covariate value per item is fit
            paths={
                "fit_tvc": _recurrent_tvc_path(
                    rc.CauseSpecificProportionalIntensity, marks=True
                )
            },
            rows=("x", "Z", "i", "c", "n", "e"),
            covariates="Z",
            drops_missing_covariate=False,
            coefficients=lambda m: np.array(
                [m.models[k].coeffs for k in m.event_types]
            ),
            # Each cause's Duane scale b absorbs a constant.
            intercept=True,
        )
    )
    out.append(
        Case(
            name="CauseSpecificAndersenGill",
            fitters=("surpyval.recurrent.CauseSpecificAndersenGill",),
            model_class="surpyval.recurrent.CauseSpecificAndersenGill",
            # cif(x, Z, event) per cause; total_cif(x, Z) over the causes
            interface=COUNTING_REGRESSION,
            data=functools.partial(recurrent_data, True, True),
            fit=_fit(rc.CauseSpecificAndersenGill),
            functions=("total_cif",),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_REC,
            Z=Z_REC,
            # fit_tvc with the item's covariates on every row is fit
            paths={
                "fit_tvc": _recurrent_tvc_path(
                    rc.CauseSpecificAndersenGill, marks=True
                )
            },
            rows=("x", "Z", "i", "c", "n", "e"),
            covariates="Z",
            drops_missing_covariate=False,
            coefficients=lambda m: np.array(
                [m.models[k].params for k in m.event_types]
            ),
            # Each cause's unspecified baseline absorbs a constant.
            intercept=True,
            rtol=1e-6,
            # Each cause's event histories from its step baseline, pooled
            draw=lambda m, s: m.time_terminated_simulation_data(
                60.0, [1.0], items=4, random_state=s
            ).x,
            explicit_seed=True,
        )
    )
    # One gamma frailty per item on every event type's intensity; the
    # types' correlation, of two of them, is checked in its own tests.
    out.append(
        Case(
            name="CauseSpecificFrailty",
            fitters=("surpyval.recurrent.CauseSpecificFrailty",),
            model_class="surpyval.recurrent.CauseSpecificFrailty",
            interface=COUNTING_REGRESSION,
            data=frailty_recurrent_marked_data,
            fit=_fit(rc.CauseSpecificFrailty),
            functions=("total_cif", "total_iif"),
            event_functions=("cif", "iif"),
            events=("a", "b"),
            x=X_REC,
            Z=Z_REC,
            rows=("x", "Z", "i", "c", "n", "e"),
            covariates="Z",
            drops_missing_covariate=False,
            coefficients=lambda m: m.coeffs,
            # Each type's Duane scale b absorbs a constant.
            intercept=True,
        )
    )
    # The joint frailty model of recurrent and terminal events: the
    # recurrent part's cif / iif / mcf and the terminal event's survival
    # functions, at the query rows.
    out.append(
        Case(
            name="JointFrailty",
            fitters=("surpyval.recurrent.JointFrailty",),
            model_class="surpyval.recurrent.JointFrailtyModel",
            interface=COUNTING_REGRESSION,
            data=joint_frailty_data,
            fit=_fit(rc.JointFrailty),
            functions=("cif", "iif", "mcf", "sf", "ff", "Hf", "hf", "df"),
            x=X_JF,
            Z=Z_JF,
            paths={
                "fit_from_df": lambda d: rc.JointFrailty.fit_from_df(
                    pd.DataFrame(
                        {
                            "x": d["x"],
                            "i": d["i"],
                            "c": d["c"],
                            "terminal": d["terminal"],
                            "z": np.asarray(d["Z"])[:, 0],
                        }
                    ),
                    "x",
                    "i",
                    "c",
                    "terminal",
                    Z_cols=["z"],
                ),
                # The terminal event as the data model gives it: a = 1 on
                # its event row.
                "fit(data)": lambda d: rc.JointFrailty.fit(
                    **_joint_as_data(d)
                ),
                "fit_from_df(a_col)": lambda d: rc.JointFrailty.fit_from_df(
                    _joint_as_frame(d), "x", "i", "c", a_col="a", Z_cols=["z"]
                ),
            },
            rows=("x", "Z", "i", "c", "terminal"),
            covariates="Z",
            drops_missing_covariate=False,
            coefficients=lambda m: np.array([m.beta, m.gamma]),
            # Each part's Weibull scale absorbs a constant.
            intercept=True,
            draw=lambda m, s: (lambda r: (r["x"], r["c"], r["terminal"]))(
                m.random(4, end=15.0, Z=[0.5], random_state=s)
            ),
            explicit_seed=True,
        )
    )
    # The regression on the mean of the same data.
    out.append(
        Case(
            name="GhoshLin",
            fitters=("surpyval.recurrent.GhoshLin",),
            model_class="surpyval.recurrent.regression.GhoshLinModel",
            interface=COUNTING_REGRESSION,
            data=joint_frailty_data,
            fit=_fit(rc.GhoshLin),
            functions=("mcf",),
            x=X_JF,
            Z=Z_JF,
            paths={
                "fit_from_df": lambda d: rc.GhoshLin.fit_from_df(
                    pd.DataFrame(
                        {
                            "x": d["x"],
                            "i": d["i"],
                            "c": d["c"],
                            "terminal": d["terminal"],
                            "z": np.asarray(d["Z"])[:, 0],
                        }
                    ),
                    "x",
                    ["z"],
                    "i",
                    "c",
                    "terminal",
                ),
                "fit(data)": lambda d: rc.GhoshLin.fit(**_joint_as_data(d)),
                "fit_from_df(a_col)": lambda d: rc.GhoshLin.fit_from_df(
                    _joint_as_frame(d), "x", ["z"], "i", "c", a_col="a"
                ),
            },
            rows=("x", "Z", "i", "c", "terminal"),
            covariates="Z",
            drops_missing_covariate=False,
            coefficients=lambda m: m.beta,
            # The unspecified baseline absorbs a constant.
            intercept=True,
            rtol=1e-6,
        )
    )
    # The non-parametric mean of the same data, without its covariate.
    out.append(
        Case(
            name="TerminalMCF",
            fitters=("surpyval.recurrent.TerminalMCF",),
            model_class="surpyval.recurrent.TerminalMCF",
            interface=COUNTING,
            data=terminal_mcf_data,
            fit=_fit(rc.TerminalMCF),
            functions=("mcf",),
            x=X_JF,
            paths={
                "fit_from_df": lambda d: rc.TerminalMCF.fit_from_df(
                    pd.DataFrame(d), "x", "i", "c", "terminal"
                ),
                "fit(data)": lambda d: rc.TerminalMCF.fit(**_joint_as_data(d)),
                "fit_from_df(a_col)": lambda d: rc.TerminalMCF.fit_from_df(
                    _joint_as_frame(d), "x", "i", "c", a_col="a"
                ),
            },
            rows=("x", "i", "c", "terminal"),
            rtol=1e-9,
        )
    )
    # The Poisson processes with a shared frailty (``frailty=``): each
    # item its own cluster.
    shared = "surpyval.recurrent.SharedFrailtyModel"
    for name, family in (
        ("CrowAMSAA", "gamma"),
        ("CoxLewis", "gamma"),
        ("Duane", "lognormal"),
        ("CrowAMSAA", "inverse_gaussian"),
    ):
        fitter = getattr(rc, name)
        out.append(
            Case(
                name=f"{name}[frailty={family}]",
                fitters=(f"surpyval.recurrent.{name}",),
                model_class=shared,
                interface=COUNTING,
                data=frailty_recurrent_data,
                fit=_fit(fitter, frailty=family),
                functions=("cif", "iif", "mcf"),
                x=X_REC,
                rows=("x", "i", "c", "n"),
                paths={
                    "fit(data)": _recurrent_data_path(fitter, frailty=family),
                    "fit_from_df": lambda d, f=fitter, fam=family: (
                        f.fit_from_df(
                            pd.DataFrame(
                                {k: d[k] for k in ("x", "i", "c", "n")}
                            ),
                            "x",
                            "i",
                            "c",
                            "n",
                            frailty=fam,
                        )
                    ),
                },
            )
        )
    for family in ("gamma", "lognormal"):
        out.append(
            Case(
                name=f"ProportionalIntensityNHPP[frailty={family}]",
                fitters=("surpyval.recurrent.ProportionalIntensityNHPP",),
                model_class=shared,
                interface=COUNTING_REGRESSION,
                data=functools.partial(frailty_recurrent_data, True),
                fit=_fit(rc.ProportionalIntensityNHPP, frailty=family),
                functions=("cif", "iif", "mcf"),
                x=X_REC,
                Z=Z_REC,
                paths={
                    "fit_from_df": lambda d, fam=family: (
                        rc.ProportionalIntensityNHPP.fit_from_df(
                            pd.DataFrame(
                                {
                                    **{k: d[k] for k in ("x", "i", "c", "n")},
                                    "z": np.asarray(d["Z"])[:, 0],
                                }
                            ),
                            "x",
                            ["z"],
                            "i",
                            "c",
                            "n",
                            frailty=fam,
                        )
                    ),
                },
                rows=("x", "Z", "i", "c", "n"),
                covariates="Z",
                drops_missing_covariate=False,
                coefficients=lambda m: m.coeffs,
                # The Duane scale b absorbs a constant.
                intercept=True,
            )
        )
    # A frailty for each item within its cluster's (``nested=True``)
    nested = {"frailty": "gamma", "nested": True}
    of_item = {k + 1: k // 3 for k in range(15)}
    model = "surpyval.recurrent.NestedFrailtyModel"
    out.append(
        Case(
            name="CrowAMSAA[frailty=gamma,nested]",
            fitters=("surpyval.recurrent.CrowAMSAA",),
            model_class=model,
            interface=COUNTING,
            data=nested_recurrent_data,
            fit=_fit(rc.CrowAMSAA, **nested),
            functions=("cif", "iif", "mcf"),
            x=X_REC,
            rows=("x", "i", "c", "n", "cluster"),
            # (an item without a cluster is refused, not dropped)
            paths={
                "fit(data)": _recurrent_data_path(
                    rc.CrowAMSAA, cluster=of_item, **nested
                ),
                "fit_from_df": lambda d: rc.CrowAMSAA.fit_from_df(
                    pd.DataFrame({k: d[k] for k in ("x", "i", "c", "n")}),
                    "x",
                    "i",
                    "c",
                    "n",
                    cluster=d["cluster"],
                    **nested,
                ),
            },
        )
    )
    out.append(
        Case(
            name="ProportionalIntensityNHPP[frailty=gamma,nested]",
            fitters=("surpyval.recurrent.ProportionalIntensityNHPP",),
            model_class=model,
            interface=COUNTING_REGRESSION,
            data=functools.partial(nested_recurrent_data, True),
            fit=_fit(rc.ProportionalIntensityNHPP, **nested),
            functions=("cif", "iif", "mcf"),
            x=X_REC,
            Z=Z_REC,
            paths={
                "fit_from_df": lambda d: (
                    rc.ProportionalIntensityNHPP.fit_from_df(
                        pd.DataFrame(
                            {
                                **{k: d[k] for k in ("x", "i", "c", "n")},
                                "z": np.asarray(d["Z"])[:, 0],
                            }
                        ),
                        "x",
                        ["z"],
                        "i",
                        "c",
                        "n",
                        cluster=d["cluster"],
                        **nested,
                    )
                ),
            },
            rows=("x", "Z", "i", "c", "n", "cluster"),
            # (an item without a cluster is refused, not dropped)
            covariates="Z",
            drops_missing_covariate=False,
            coefficients=lambda m: m.coeffs,
            # The Duane scale b absorbs a constant.
            intercept=True,
        )
    )
    # A count above one is refused on an observed recurrent event (the
    # xicn convention: several events at one instant are not a count).
    no_counts = {
        "counts": "the xicn format refuses a count above 1 on an event row"
    }
    return [
        _with_data_path(replace(c, exclude={**no_counts, **c.exclude}))
        for c in out
    ]


def _recurrent_as_data(d):
    """The fixture's arrays as one SurpyvalData with units ``i`` (its
    ``x``), the other entries (options) kept."""
    keys = ("x", "i", "c", "n", "Z", "e")
    data = sp.SurpyvalData(
        **{k: (d[k].tolist() if k == "i" else d[k]) for k in keys if k in d}
    )
    return {"x": data, **{k: v for k, v in d.items() if k not in keys}}


def _with_data_path(case):
    """The case with its ``fit(data)`` path: the fixture as a
    SurpyvalData, fitted by the case's own ``fit`` (unless the case has
    its own)."""
    return replace(
        case,
        paths={
            "fit(data)": lambda d, fit=case.fit: fit(_recurrent_as_data(d)),
            **case.paths,
        },
    )


def _joint_terminal_rows(d):
    """The joint frailty fixture's rows in the data model: the closing
    row of a unit's terminal event (``c = 1``, ``terminal = 1``) is its
    event row with ``a = 1``."""
    c, t = np.asarray(d["c"]), np.asarray(d["terminal"])
    ended = (c == 1) & (t == 1)
    return np.where(ended, 0, c), ended.astype(int)


def _joint_as_data(d):
    """The joint frailty fixture as one SurpyvalData (its ``x``), the
    other entries (options) kept."""
    c, a = _joint_terminal_rows(d)
    keys = ("x", "i", "c", "terminal", "Z")
    data = sp.SurpyvalData(
        x=d["x"], c=c, a=a, i=np.asarray(d["i"]).tolist(), Z=d.get("Z")
    )
    return {"x": data, **{k: v for k, v in d.items() if k not in keys}}


def _joint_as_frame(d):
    """The joint frailty fixture as a table with the terminal flag a."""
    c, a = _joint_terminal_rows(d)
    return pd.DataFrame(
        {
            "x": d["x"],
            "i": d["i"],
            "c": c,
            "a": a,
            **({"z": np.asarray(d["Z"])[:, 0]} if "Z" in d else {}),
        }
    )


# ---------------------------------------------------------------------------
# Degradation
# ---------------------------------------------------------------------------
def _readings(d):
    """The readings ``x``, ``y``, ``i`` of a degradation fixture as a
    Measurements (units as first seen, each in time order: the arrays'
    own order)."""
    store = {}
    for t, v, k in zip(d["x"], d["y"], np.asarray(d["i"]).tolist()):
        store.setdefault(k, {})[float(t)] = float(v)
    return sp.Measurements(store)


def _readings_paths(fitter, **kw):
    """A degradation fitter's fits from a Measurements and from a
    SurpyvalData holding it (``data.m``), each unit's life row running."""

    def from_data(d):
        m = _readings(d)
        life = sp.SurpyvalData(
            np.full(m.n_units, 1e4), c=np.ones(m.n_units), i=m.ids, m=m
        )
        return fitter.fit(life, **kw)

    return {
        "fit(measurements)": lambda d: fitter.fit(_readings(d), **kw),
        "fit(data)": from_data,
    }


def _degradation():
    def da(path, label=None):
        return Case(
            name=f"DegradationAnalysis[{label or path}]",
            fitters=(
                ("surpyval.degradation.DegradationAnalysis",)
                if path == "linear"
                else ()
            ),
            model_class="surpyval.degradation.DegradationModel",
            interface=UNIVARIATE,
            data=path_data,
            fit=_fit(dg.DegradationAnalysis, threshold=150.0, path=path),
            functions=UNI_FUNCTIONS + ("qf",),
            x=X_PATH,
            rows=("x", "y", "i"),
            paths={
                "fit_from_df": lambda d: dg.DegradationAnalysis.fit_from_df(
                    pd.DataFrame(d), threshold=150.0, path=path
                ),
                **_readings_paths(
                    dg.DegradationAnalysis, threshold=150.0, path=path
                ),
            },
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            exclude={"counts": "degradation readings carry no counts"},
        )

    # the spline with one knot the fit places from the readings
    out = [da("linear"), da("power")]
    out.append(da(dg.SplinePath.natural(df=2), "spline"))
    for name in ("WienerProcess", "GammaProcess"):
        fitter = getattr(dg, name)
        out.append(
            Case(
                name=name,
                fitters=(f"surpyval.degradation.{name}",),
                model_class=f"surpyval.degradation.{name}Model",
                interface=UNIVARIATE,
                data=process_data,
                fit=_fit(fitter, threshold=100.0),
                functions=UNI_FUNCTIONS + ("qf",),
                x=X_PROC,
                rows=("x", "y", "i"),
                paths={
                    "fit_from_df": lambda d, f=fitter: f.fit_from_df(
                        pd.DataFrame(d), threshold=100.0
                    ),
                    **_readings_paths(fitter, threshold=100.0),
                },
                draw=lambda m, s: m.random(15, random_state=s),
                explicit_seed=True,
                exclude={"counts": "degradation readings carry no counts"},
            )
        )
    out.append(
        Case(
            name="DestructiveDegradation",
            fitters=("surpyval.degradation.DestructiveDegradation",),
            model_class="surpyval.degradation.DestructiveDegradationModel",
            interface=UNIVARIATE,
            data=destructive_data,
            fit=_fit(dg.DestructiveDegradation, threshold=20.0),
            functions=("sf", "ff", "df", "Hf"),
            x=X_DESTR,
            rows=("x", "y"),
            exclude={
                "counts": "destructive readings carry no counts",
                "df_hf_sf": "DestructiveDegradationModel has no hf",
                "qf_ff": "DestructiveDegradationModel has no qf",
            },
        )
    )
    out.append(
        Case(
            name="InducedFailureDistribution",
            fitters=(),
            model_class="surpyval.degradation.InducedFailureDistribution",
            interface=UNIVARIATE,
            data=path_data,
            fit=lambda d: dg.DegradationAnalysis.fit(
                **d, threshold=150.0
            ).induced_life(n_samples=400, random_state=0),
            functions=("sf", "ff"),
            x=X_PATH,
            rows=("x", "y", "i"),
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            exclude={
                "counts": "degradation readings carry no counts",
                "df_hf_sf": "a Monte Carlo distribution: no hf or df",
                "qf_ff": "an empirical distribution of simulated lives",
            },
        )
    )
    return out


# ---------------------------------------------------------------------------
# Copulas
# ---------------------------------------------------------------------------
_COPULA_FAMILIES = (
    "Independence",
    "Clayton",
    "Gumbel",
    "Frank",
    "Gaussian",
    "Joe",
    "AMH",
    "StudentT",
)


# The rotation option (#157), on one family: (case name, family, rotation)
_ROTATED_COPULAS = (("ClaytonCopula[rotation=180]", "Clayton", 180),)


def _copulas():
    out = []
    plain = [(f"{name}Copula", name, 0) for name in _COPULA_FAMILIES]
    for case_name, name, rotation in plain + list(_ROTATED_COPULAS):
        fitter = getattr(mv, name)
        rotated = {"rotation": rotation} if rotation else {}

        def from_params(d, f=fitter, r=rotated):
            m = f.fit(**d, margins=[sp.Weibull, sp.Weibull], **r)
            return f.from_params(m.params, margins=m.margins, **r)

        out.append(
            Case(
                name=case_name,
                fitters=(f"surpyval.multivariate.{name}",),
                model_class="surpyval.multivariate.CopulaModel",
                interface=BIVARIATE,
                data=copula_data,
                fit=_fit(fitter, margins=[sp.Weibull, sp.Weibull], **rotated),
                functions=("sf", "cdf", "pdf"),
                x=X_COP,
                rows=("x", "n"),
                paths={"from_params": from_params},
                draw=lambda m, s: m.random(15, random_state=s),
                explicit_seed=True,
            )
        )
    # Non-parametric margins: the maximum pseudo-likelihood estimate from
    # the ranks, on complete data with no counts.
    semi = _fit(mv.Clayton, margins=[sp.KaplanMeier, sp.KaplanMeier])
    out.append(
        Case(
            name="ClaytonCopula[margins=KaplanMeier]",
            fitters=("surpyval.multivariate.Clayton",),
            model_class="surpyval.multivariate.CopulaModel",
            interface=BIVARIATE,
            data=lambda: {"x": copula_data()["x"]},
            fit=semi,
            functions=("sf", "cdf"),
            x=X_COP,
            rows=("x",),
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            exclude={
                "counts": "the fixture is the rank-based covariance's case, "
                "complete rows with no counts (a count above 1 is a tie, "
                "which it refuses); the parametric-margin copulas check "
                "counts",
            },
        )
    )
    return out


def _copula_covariates(d):
    """The fixture's per-row covariates as ``CopulaRegression`` takes
    them: the load on the first series, the group on the second."""
    rest = {k: v for k, v in d.items() if k not in ("load", "group")}
    load, group = (np.asarray(d[k], dtype=float) for k in ("load", "group"))
    return rest, load[:, None], group[:, None]


def _copula_regression_options(name):
    """The family, margins and (whether) the dependence's covariates of a
    ``CopulaRegression`` case."""
    if name == "CopulaRegression":
        return {"copula": mv.Clayton, "margins": [sp.WeibullPH] * 2}, False
    return {
        "copula": mv.Frank,
        "margins": [sp.WeibullPH, sp.WeibullAFT],
    }, True


def _copula_regressions():
    out = []
    for name in ("CopulaRegression", "CopulaRegression[dependence]"):
        options, follows = _copula_regression_options(name)

        def fit(d, options=options, follows=follows):
            rest, first, second = _copula_covariates(d)
            if follows:
                rest["Z_dependence"] = first
            return mv.CopulaRegression.fit(
                Z=[first, second], **options, **rest
            )

        call = {"Z": Z_COP}
        if follows:
            call["Z_dependence"] = [0.5]
        out.append(
            Case(
                name=name,
                fitters=("surpyval.multivariate.CopulaRegression",),
                model_class="surpyval.multivariate.CopulaRegressionModel",
                interface=BIVARIATE,
                data=copula_covariate_data,
                fit=fit,
                functions=("sf", "cdf", "pdf"),
                x=X_COP,
                call_kwargs=call,
                rows=("x", "n", "load", "group"),
                draw=lambda m, s, call=call: m.random(
                    15, **call, random_state=s
                ),
                explicit_seed=True,
                starve=lambda d, fit=fit: fit(_comonotone(d)),
            )
        )
    return out


def _dabrowska():
    # Dabrowska's non-parametric joint survival of two lifetimes, on the
    # copula fixture with its second series' longest four lives censored
    # (so the censoring is exercised).
    def data():
        d = copula_data()
        c = np.zeros(d["x"].shape, int)
        c[np.argsort(d["x"][:, 1])[-4:], 1] = 1
        return {**d, "c": c}

    def common():
        # The same pairs with one follow-up time per unit: the four with
        # the longest second lives are followed only until the first of
        # their two times, both censored there (Lin-Ying needs this)
        d = copula_data()
        x = d["x"].copy()
        c = np.zeros(x.shape, int)
        rows = np.argsort(x[:, 1])[-4:]
        x[rows] = np.min(x[rows], axis=1, keepdims=True)
        c[rows] = 1
        return {**d, "x": x, "c": c}

    return [
        Case(
            name="Dabrowska",
            fitters=("surpyval.multivariate.Dabrowska",),
            model_class="surpyval.multivariate.BivariateNonParametric",
            interface=BIVARIATE,
            data=data,
            fit=lambda d: mv.Dabrowska.fit(**d),
            functions=("sf", "ff", "cdf"),
            x=X_COP,
            rows=("x", "c", "n"),
            rtol=1e-12,
            starve=None,
            exclude={
                "convergence": "a closed-form estimate: nothing to starve",
                "maximum": "a closed-form estimate, not a search for a "
                "maximum",
            },
        )
    ] + [
        Case(
            name=f"Dabrowska[{estimator}]",
            fitters=("surpyval.multivariate.Dabrowska",),
            model_class="surpyval.multivariate.BivariateNonParametric",
            interface=BIVARIATE,
            data=data_for,
            fit=lambda d, e=estimator: mv.Dabrowska.fit(
                **d, estimator=e, common_censoring=e == "lin-ying"
            ),
            functions=("sf", "ff", "cdf"),
            x=X_COP,
            rows=("x", "c", "n"),
            rtol=1e-12,
            starve=None,
            exclude={
                "convergence": "a closed-form estimate: nothing to starve",
                "maximum": "a closed-form estimate, not a search for a "
                "maximum",
            },
        )
        for estimator, data_for in (
            ("prentice-cai", data),
            ("lin-ying", common),
        )
    ]


def _bivariate_turnbull_data():
    # The copula fixture's pairs seen at inspections, 3 and 1 apart, in
    # three groups of units a quarter of that out of step: left, interval
    # and right censored (the inspections stop at 13 and 7)
    d = copula_data()
    gap = np.array([3.0, 1.0])
    step = (np.arange(20) % 3)[:, None] * gap / 4
    xl = np.floor((d["x"] + step) / gap) * gap - step
    xr, xl = xl + gap, np.maximum(xl, 0.0)
    c = np.full(xl.shape, 2)
    c[xl == 0] = -1
    c[d["x"] > np.array([13.0, 7.0])] = 1
    out = {**d, "x": np.where(c == -1, xr, xl), "c": c, "xl": xl, "xr": xr}
    # (a right-censored unit second: the checks that spoil row 1's time need
    # one whose x is read, which an interval-censored row's is not)
    order = np.r_[0, 19, 1:19]
    return {key: value[order] for key, value in out.items()}


def _bivariate_turnbull():
    return [
        Case(
            name="BivariateTurnbull",
            fitters=("surpyval.multivariate.BivariateTurnbull",),
            model_class="surpyval.multivariate.BivariateTurnbullModel",
            interface=BIVARIATE,
            data=_bivariate_turnbull_data,
            fit=lambda d: mv.BivariateTurnbull.fit(**d),
            functions=("sf", "ff", "cdf"),
            x=X_COP,
            rows=("x", "c", "n", "xl", "xr"),
            times=("x", "xl", "xr"),
            rtol=1e-8,
            starve=lambda d: mv.BivariateTurnbull.fit(**d, max_iter=1),
        )
    ]


# Copulas of more than two series: (case name, family, structure; None for
# the exchangeable Archimedean families, which have one)
_COPULAS_ND = (
    ("GaussianCopula[D=3]", "Gaussian", "unstructured"),
    ("GaussianCopula[D=3,exchangeable]", "Gaussian", "exchangeable"),
    ("StudentTCopula[D=3]", "StudentT", "unstructured"),
    ("ClaytonCopula[D=3]", "Clayton", None),
    ("GumbelCopula[D=3]", "Gumbel", None),
    ("FrankCopula[D=3]", "Frank", None),
    ("JoeCopula[D=3]", "Joe", None),
)

_ONE_PARAMETER_ND = tuple(
    name for name, _, structure in _COPULAS_ND if structure is None
)


def _copulas_nd():
    out = []
    for case_name, name, structure in _COPULAS_ND:
        fitter = getattr(mv, name)
        options = {} if structure is None else {"structure": structure}

        def from_params(d, f=fitter, o=options):
            m = f.fit(**d, margins=[sp.Weibull] * 3, **o)
            return f.from_params(m.params, margins=m.margins, **o)

        out.append(
            Case(
                name=case_name,
                fitters=(f"surpyval.multivariate.{name}",),
                model_class="surpyval.multivariate.CopulaModel",
                interface=BIVARIATE,
                data=copula3_data,
                fit=_fit(fitter, margins=[sp.Weibull] * 3, **options),
                functions=("sf", "cdf", "pdf"),
                x=X_COP3,
                rows=("x", "n"),
                paths={"from_params": from_params},
                draw=lambda m, s: m.random(15, random_state=s),
                explicit_seed=True,
            )
        )
    return out


# A vine of given pair-copulas on three series (its order and families
# fixed, so that every refit of the fixture fits the same vine)
_VINE = {
    "order": [0, 1, 2],
    "families": [[mv.Gaussian, mv.Clayton], [mv.Frank]],
}


def _vines():
    def from_params(d):
        m = mv.Vine.fit(**d, margins=[sp.Weibull] * 3, **_VINE)
        return mv.Vine.from_params(m.params, margins=m.margins, **_VINE)

    return [
        Case(
            name="VineCopula[D=3]",
            fitters=("surpyval.multivariate.Vine",),
            model_class="surpyval.multivariate.CopulaModel",
            interface=BIVARIATE,
            data=copula3_data,
            fit=_fit(mv.Vine, margins=[sp.Weibull] * 3, **_VINE),
            functions=("pdf",),
            x=X_COP3,
            rows=("x", "n"),
            paths={"from_params": from_params},
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            exclude={
                "bounds": "a vine has no joint sf or CDF to check (they "
                "refuse, saying to estimate them from draws); its density "
                "is checked against the Gaussian copula's in test_vine.py",
            },
        ),
        # The same vine with its middle series (not an end of the order)
        # censored in some rows: their likelihood is a quadrature
        Case(
            name="VineCopula[D=3,censored]",
            fitters=("surpyval.multivariate.Vine",),
            model_class="surpyval.multivariate.CopulaModel",
            interface=BIVARIATE,
            data=copula3_censored_data,
            fit=_fit(mv.Vine, margins=[sp.Weibull] * 3, **_VINE),
            functions=("pdf",),
            x=X_COP3,
            rows=("x", "c", "n"),
            paths={"from_params": from_params},
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            exclude={
                "bounds": "a vine has no joint sf or CDF to check (they "
                "refuse, saying to estimate them from draws); its censored "
                "likelihood is checked against the Gaussian copula's and "
                "scipy's integrals in test_vine_censoring_anywhere.py",
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Joint models of a marker and a lifetime (#891)
# ---------------------------------------------------------------------------
def _joint_coefficients(model):
    """A joint model's covariate coefficients: the hazard's, then each path
    parameter's shifts of its mean (a row each)."""
    names, params = model.parameter_names, np.asarray(model.params, float)
    # with failure modes, each mode's hazard coefficients (a row each)
    hazards = (
        [model.feature_names]
        if model.causes is None
        else [
            [f"{cause}: {f}" for f in model.feature_names]
            for cause in model.causes
        ]
    )
    rows = hazards + [
        [f"{a}_{f}" for f in model.feature_names]
        for a in model.path_model.parameter_names
    ]
    return np.array([[params[names.index(n)] for n in row] for row in rows])


def _joint_readings_paths(fitter):
    """A joint fitter's fits with the readings as a Measurements matched by
    unit: beside the life arrays (``i=``, ``m=``), and in a SurpyvalData
    (``data.m``)."""

    def readings(d):
        ids = [f"u{k}" for k in range(len(d["x"]))]
        return ids, sp.Measurements(
            {k: dict(r) for k, r in zip(ids, d["markers"])}
        )

    def from_arrays(d):
        ids, m = readings(d)
        return fitter.fit(
            d["x"], c=d["c"], n=d["n"], Z=d["Z"], i=ids, m=m, e=d.get("e")
        )

    def from_data(d):
        ids, m = readings(d)
        return fitter.fit(
            sp.SurpyvalData(
                d["x"],
                c=d["c"],
                n=d["n"],
                Z=d["Z"],
                i=ids,
                m=m,
                e=d.get("e"),
            )
        )

    return {"fit(measurements)": from_arrays, "fit(data)": from_data}


def _joint():
    """The joint models, predicting for one item read four times and still
    running at 400 (``JOINT_ITEM``) through the array form ``sf(x, Z,
    markers=..., given=...)``: one covariate vector a call. The hazard
    follows the marker's current value (``WeibullJointPH``), its slope,
    the area under it, or its value and slope together, or its value 90
    days earlier (a lag), or the area with exposure fading over 180 days
    (a weight), or its value with the line's start and rate uncorrelated
    between items (``random_effects="diagonal"``), or the value of a
    spline path with one knot placed from the readings, its bend common
    to all items (``[spline]``); or the marker's value speeds up the
    item's ageing (``WeibullJointAFT``); or the items fail by one of two
    failure modes, each with a baseline, a coefficient and an effect of
    its own (``[causes]``: the fit of data with event types ``e``), the
    accelerated ones each ageing the item at a rate of its own."""
    fitters = {
        "WeibullJointPH": sp.WeibullJointPH,
        "WeibullJointAFT": sp.WeibullJointAFT,
        "WeibullJointPH[slope]": sp.JointPH(sp.Weibull, link="slope"),
        "WeibullJointPH[cumulative]": sp.JointPH(
            sp.Weibull, link="cumulative"
        ),
        "WeibullJointPH[value+slope]": sp.JointPH(
            sp.Weibull, link=["value", "slope"]
        ),
        "WeibullJointPH[lag]": sp.JointPH(sp.Weibull, lag=90.0),
        "WeibullJointPH[weight]": sp.JointPH(
            sp.Weibull, link="cumulative", weight=("exponential", 180.0)
        ),
        "WeibullJointPH[diagonal]": sp.JointPH(
            sp.Weibull, random_effects="diagonal"
        ),
        "WeibullJointPH[spline]": sp.JointPH(
            sp.Weibull,
            dg.SplinePath.natural(df=2),
            varying=("level", "rate"),
        ),
        "WeibullJointPH[causes]": sp.WeibullJointPH,
        "WeibullJointAFT[causes]": sp.WeibullJointAFT,
    }
    out = []
    for name, fitter in fitters.items():
        causes = name.endswith("[causes]")
        case = regression(
            name,
            fitter,
            # the links are ways of calling the one public factory
            fitters=(f"surpyval.{name}",) if "[" not in name else (),
            model_class="surpyval.univariate.joint.JointModel",
            data=joint_causes_data if causes else joint_data,
            x=X_JOINT,
            Z=np.ones((X_JOINT.size, 1)),
            functions=("sf", "ff"),
            z_style="single",
            paths={
                "fit_from_df": lambda d, fitter=fitter: fitter.fit_from_df(
                    pd.DataFrame(
                        {
                            "x": d["x"],
                            "c": d["c"],
                            "n": d["n"],
                            "z0": np.asarray(d["Z"])[:, 0],
                            "markers": list(d["markers"]),
                            **({"e": d["e"]} if "e" in d else {}),
                        }
                    ),
                    x_col="x",
                    markers_col="markers",
                    c_col="c",
                    n_col="n",
                    Z_cols=["z0"],
                    e_col="e" if "e" in d else None,
                ),
                **_joint_readings_paths(fitter),
            },
            rows=("x", "Z", "c", "n", "markers") + (("e",) if causes else ()),
            coefficients=_joint_coefficients,
            intercept=True,
            draw=None,
            exclude={
                "random_sf": "an item's draws depend on its readings: "
                "JointModel.predict(...).random(size) draws for one item",
                "row_independence": "one item a call (Z is its covariate "
                "vector), so there are no rows to mix up",
                **(
                    {
                        "units": "the lag is a fixed age (90 days): in "
                        "another unit the same model is JointPH(Weibull, "
                        "lag=90 * k)"
                    }
                    if name.endswith("[lag]")
                    else {}
                ),
                **(
                    {
                        "units": "the weight's scale is a fixed time (180 "
                        "days): in another unit the same model is "
                        "JointPH(Weibull, link='cumulative', "
                        "weight=('exponential', 180 * k))"
                    }
                    if name.endswith("[weight]")
                    else {}
                ),
            },
        )
        out.append(
            replace(
                case,
                times=("x", "markers"),
                call_kwargs=dict(JOINT_ITEM),
                call_times=("markers", "given"),
                events=("a", "b") if causes else (),
            )
        )
    return out


def _joint_markers():
    """The joint model of two markers (``JointPH(Weibull, {name: path,
    ...})``): :func:`joint_markers_data`'s vibration and temperature,
    each a line with its level varying between items (correlated across
    the markers) and a common rate, the hazard following both markers'
    values; predicting for one item read with both and still running at
    400 (``JOINT_MARKERS_ITEM``). ``[markers+causes]`` is the same model
    of :func:`joint_marker_causes_data`'s items, failing by one of two
    modes, each with a baseline, a coefficient and an effect of each
    marker of its own (``e``)."""
    fitter = sp.JointPH(
        sp.Weibull,
        {"vibration": dg.LinearPath, "temperature": dg.LinearPath},
        varying=["vibration.a", "temperature.a"],
    )

    def measurements(d):
        ids = [f"u{k}" for k in range(len(d["x"]))]
        return ids, sp.Measurements(
            {
                name: {i: dict(r[name]) for i, r in zip(ids, d["markers"])}
                for name in ("vibration", "temperature")
            }
        )

    def from_arrays(d):
        ids, m = measurements(d)
        return fitter.fit(
            d["x"], c=d["c"], n=d["n"], Z=d["Z"], i=ids, m=m, e=d.get("e")
        )

    def from_data(d):
        ids, m = measurements(d)
        return fitter.fit(
            sp.SurpyvalData(
                d["x"],
                c=d["c"],
                n=d["n"],
                Z=d["Z"],
                i=ids,
                m=m,
                e=d.get("e"),
            )
        )

    def from_df(d):
        return fitter.fit_from_df(
            pd.DataFrame(
                {
                    "x": d["x"],
                    "c": d["c"],
                    "n": d["n"],
                    "z0": np.asarray(d["Z"])[:, 0],
                    "markers": list(d["markers"]),
                    **({"e": d["e"]} if "e" in d else {}),
                }
            ),
            x_col="x",
            markers_col="markers",
            c_col="c",
            n_col="n",
            Z_cols=["z0"],
            e_col="e" if "e" in d else None,
        )

    out = []
    for name, data in (
        ("WeibullJointPH[markers]", joint_markers_data),
        ("WeibullJointPH[markers+causes]", joint_marker_causes_data),
    ):
        causes = name.endswith("causes]")
        case = regression(
            name,
            fitter,
            fitters=(),
            model_class="surpyval.univariate.joint.JointModel",
            data=data,
            x=X_JOINT,
            Z=np.ones((X_JOINT.size, 1)),
            functions=("sf", "ff"),
            z_style="single",
            paths={
                "fit_from_df": from_df,
                "fit(measurements)": from_arrays,
                "fit(data)": from_data,
            },
            rows=("x", "Z", "c", "n", "markers") + (("e",) if causes else ()),
            coefficients=_joint_coefficients,
            intercept=True,
            draw=None,
            exclude={
                "random_sf": "an item's draws depend on its readings: "
                "JointModel.predict(...).random(size) draws for one item",
                "row_independence": "one item a call (Z is its covariate "
                "vector), so there are no rows to mix up",
            },
        )
        out.append(
            replace(
                case,
                times=("x", "markers"),
                call_kwargs=dict(JOINT_MARKERS_ITEM),
                call_times=("markers", "given"),
                events=("a", "b") if causes else (),
            )
        )
    return out


# ---------------------------------------------------------------------------
# Royston-Parmar (spline baseline) regression: PH and PO on the spline
# ---------------------------------------------------------------------------
def _spline_regression():
    out = []
    for name, extra in (
        ("RoystonParmarPH", ("surpyval.RoystonParmarRegression",)),
        ("RoystonParmarPO", ()),
    ):
        out.append(
            regression(
                name,
                getattr(sp, name),
                fitters=(f"surpyval.{name}",) + extra,
                intercept=True,
                slow=frozenset() if name.endswith("PH") else REFIT_PROPERTIES,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Distributional regression: covariates on every parameter
# ---------------------------------------------------------------------------
def _distributional_coefficients(model):
    """A distributional regression's coefficients, a row per parameter
    (every covariate is on every parameter in the fixtures)."""
    params = np.asarray(model.params, dtype=float)
    rows, start = [], model.k_dist
    for cols in model.covariate_positions:
        rows.append(params[start : start + len(cols)])
        start += len(cols)
    return np.array(rows)


DISTRIBUTIONAL_BASELINES = BASELINES + ("LogLogistic",)
FAST_DISTRIBUTIONAL = ("WeibullDistributional", "LogNormalDistributional")


def _distributional():
    out = []
    for base in DISTRIBUTIONAL_BASELINES:
        name = base + "Distributional"
        out.append(
            regression(
                name,
                getattr(sp, name),
                model_class=(
                    "surpyval.univariate.regression."
                    "DistributionalRegressionModel"
                ),
                fitters=(f"surpyval.{name}",)
                + (
                    (
                        "surpyval.Distributional",
                        "surpyval.univariate.regression.DistributionalFitter",
                    )
                    if base == "Weibull"
                    else ()
                ),
                slow=(
                    frozenset()
                    if name in FAST_DISTRIBUTIONAL
                    else REFIT_PROPERTIES
                ),
                coefficients=_distributional_coefficients,
                intercept=True,
            )
        )
    return out


# ---------------------------------------------------------------------------
# Mixture-cure regression: the distributional regression of a lifetime
# with a fraction that never fails
# ---------------------------------------------------------------------------
def _cure_coefficients(model):
    """A mixture-cure regression's coefficients, a row for each
    parameter that has covariates (in the fixtures the latency's life
    parameter and the incidence, both on every column)."""
    params = np.asarray(model.params, dtype=float)
    rows, start = [], model.k_dist
    for cols in model.covariate_positions:
        if len(cols):
            rows.append(params[start : start + len(cols)])
        start += len(cols)
    return np.array(rows)


CURE_LATENCIES = (
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Gamma",
    "Exponential",
)
FAST_CURE = ("WeibullMixtureCure",)


def _mixture_cure():
    out = []
    for base in CURE_LATENCIES:
        name = base + "MixtureCure"
        out.append(
            regression(
                name,
                getattr(sp, name),
                data=cure_data,
                # A MixtureCureModel is a DistributionalRegressionModel:
                # declared as one, so every table keyed by the model's
                # class applies to it.
                model_class=(
                    "surpyval.univariate.regression."
                    "DistributionalRegressionModel"
                ),
                fitters=(f"surpyval.{name}",)
                + (
                    (
                        "surpyval.MixtureCure",
                        "surpyval.univariate.regression.MixtureCureFitter",
                        "surpyval.univariate.regression.MixtureCureModel",
                    )
                    if base == "Weibull"
                    else ()
                ),
                slow=(frozenset() if name in FAST_CURE else REFIT_PROPERTIES),
                coefficients=_cure_coefficients,
                intercept=True,
            )
        )
    return out


FAST_PROMOTION = ("WeibullPromotionTimeCure",)


def _promotion_time_cure():
    """The promotion-time cure regressions on the mixture-cure fixture
    (its plateau identifies theta as it identifies lfp_p), with the
    default covariates: every column on theta."""
    out = []
    for base in CURE_LATENCIES:
        name = base + "PromotionTimeCure"
        out.append(
            regression(
                name,
                getattr(sp, name),
                data=cure_data,
                model_class=(
                    "surpyval.univariate.regression."
                    "DistributionalRegressionModel"
                ),
                fitters=(f"surpyval.{name}",)
                + (
                    (
                        "surpyval.PromotionTimeCure",
                        "surpyval.univariate.regression."
                        "PromotionTimeCureFitter",
                        "surpyval.univariate.regression."
                        "PromotionTimeCureModel",
                    )
                    if base == "Weibull"
                    else ()
                ),
                slow=(
                    frozenset() if name in FAST_PROMOTION else REFIT_PROPERTIES
                ),
                coefficients=_cure_coefficients,
                intercept=True,
            )
        )
    return out


FAST_ZI = ("WeibullZeroInflated",)


def _zero_inflated():
    out = []
    for base in CURE_LATENCIES:
        name = base + "ZeroInflated"
        out.append(
            regression(
                name,
                getattr(sp, name),
                data=zi_reg_data,
                # A ZeroInflatedModel is a DistributionalRegressionModel:
                # declared as one, so every table keyed by the model's
                # class applies to it.
                model_class=(
                    "surpyval.univariate.regression."
                    "DistributionalRegressionModel"
                ),
                fitters=(f"surpyval.{name}",)
                + (
                    (
                        "surpyval.ZeroInflated",
                        "surpyval.univariate.regression.ZeroInflatedFitter",
                        "surpyval.univariate.regression.ZeroInflatedModel",
                    )
                    if base == "Weibull"
                    else ()
                ),
                slow=(frozenset() if name in FAST_ZI else REFIT_PROPERTIES),
                coefficients=_cure_coefficients,
                intercept=True,
            )
        )
    return out


def _service_bounds(how, extra):
    """The bounds of a service-ageing model by ``how`` (Wald where
    ``None``)."""
    label = "" if how is None else f"[{how}]"
    common = dict(rtol=extra.get("rtol", 1e-8))
    if how is not None:
        common.update(
            kwargs={"method": how, **extra.get("kwargs", {})},
            wald=False,
            slow=True,
        )
    return (
        Bound("param_cb", kind="param", label=f"param_cb{label}", **common),
        Bound(
            "cb",
            on=_ON_SURVIVAL,
            query=(4.0, 8.0),
            label=f"cb{label}",
            **common,
        ),
        *(
            Bound(
                name,
                kind="summary",
                query=query,
                label=f"{name}{label}",
                **common,
            )
            for name, query in (
                ("cb_at_interval", ((4.0, 2.0), (8.0, 5.0))),
                ("quantile_cb_at_interval", ((0.1, 2.0), (0.5, 5.0))),
                ("mean_cb_at_interval", ((2.0,), (5.0,))),
                ("interval_effect_cb", ((1.0, 4.0), (6.0, 4.0))),
                ("ageing_rate_cb", ((1.0,), (5.0,))),
            )
        ),
    )


# ---------------------------------------------------------------------------
# Equivalent time scales (surpyval.Equivalence): one life on two clocks
# ---------------------------------------------------------------------------
FAST_EQUIVALENCE = ("WeibullEquivalence",)


def _equivalence_fit(fitter):
    def fit(d):
        return fitter.fit(**d)

    return fit


def _equivalence_df(fitter):
    def fit(d):
        df = pd.DataFrame(
            {"hours": d["x"], "starts": d["x2"], "c": d["c"], "n": d["n"]}
        )
        return fitter.fit_from_df(
            df, x_col="hours", x2_col="starts", c_col="c", n_col="n"
        )

    return fit


def _equivalence_clock(fitter):
    """The fit with the second clock as a named SecondaryClock: the
    numbers of the bare array."""

    def fit(d):
        clock = sp.SecondaryClock(d["x2"], name="starts")
        return fitter.fit(
            d["x"], clock, c=d.get("c"), n=d.get("n"), init=d.get("init")
        )

    return fit


def _equivalence_covariates():
    """The two-clock fit with covariates on the pace of both clocks."""
    fitter = sp.WeibullEquivalence

    def fit(d):
        return fitter.fit(**d)

    def fit_df(d):
        Z = np.asarray(d["Z"], dtype=float)
        df = pd.DataFrame(
            {"hours": d["x"], "starts": d["x2"], "c": d["c"], "n": d["n"]}
        )
        names = [f"z{j}" for j in range(Z.shape[1])]
        df[names] = Z
        return fitter.fit_from_df(
            df,
            x_col="hours",
            x2_col="starts",
            c_col="c",
            n_col="n",
            Z_cols=names,
        )

    return Case(
        name="WeibullEquivalence[covariates]",
        fitters=("surpyval.WeibullEquivalence",),
        model_class="surpyval.EquivalenceModel",
        interface=UNIVARIATE,
        data=equivalence_covariate_data,
        fit=fit,
        functions=UNI_FUNCTIONS + ("qf",),
        x=X_UNI,
        call_kwargs={"Z": [1.0, 0.25]},
        paths={"fit_from_df": fit_df},
        rows=("x", "x2", "c", "n", "Z"),
        times=("x",),
        covariates="Z",
        drops_missing_covariate=False,
        coefficients=lambda m: m.coefficients,
        intercept=True,
        draw=lambda m, s: m.random(
            15, rate=0.2, random_state=s, Z=[1.0, 0.25]
        ),
        explicit_seed=True,
        slow=REFIT_PROPERTIES,
    )


def _equivalence():
    out = []
    for base in CURE_LATENCIES:
        name = base + "Equivalence"
        fitter = getattr(sp, name)
        out.append(
            Case(
                name=name,
                fitters=(f"surpyval.{name}",)
                + (
                    (
                        "surpyval.Equivalence",
                        "surpyval.EquivalenceFitter",
                    )
                    if base == "Weibull"
                    else ()
                ),
                model_class="surpyval.EquivalenceModel",
                interface=UNIVARIATE,
                data=equivalence_data,
                fit=_equivalence_fit(fitter),
                functions=UNI_FUNCTIONS + ("qf",),
                x=X_UNI,
                paths={
                    "fit_from_df": _equivalence_df(fitter),
                    "SecondaryClock": _equivalence_clock(fitter),
                },
                # the second clock (starts) is a count, not a time: the
                # units property rescales the first, and k with it
                rows=("x", "x2", "c", "n"),
                times=("x",),
                draw=lambda m, s: m.random(15, rate=0.2, random_state=s),
                explicit_seed=True,
                slow=(
                    frozenset()
                    if name in FAST_EQUIVALENCE
                    else REFIT_PROPERTIES
                ),
            )
        )
    out.append(_equivalence_covariates())
    return out


# ---------------------------------------------------------------------------
# A life that ages with the time since a service (surpyval.ServiceAgeing)
# ---------------------------------------------------------------------------
FAST_SERVICE = ("WeibullServiceAgeing",)


def _service_fit(fitter, **shape):
    def fit(d):
        return fitter.fit(**d, **shape)

    return fit


def _service_df(fitter, **shape):
    def fit(d):
        df = pd.DataFrame(
            {"age": d["x"], "at": list(d["services"]), "c": d["c"]}
        )
        df["n"] = d["n"]
        return fitter.fit_from_df(
            df, "age", "at", c_col="c", n_col="n", **shape
        )

    return fit


def _service_log(d):
    """The items as a log, a row per service and each item's end last."""
    rows = [
        (f"item {j}", t, c, n)
        for j, (x, at, end, count) in enumerate(
            zip(d["x"], d["services"], d["c"], d["n"])
        )
        for t, c, n in [*((s, 1, count) for s in at), (x, end, count)]
    ]
    return pd.DataFrame(rows, columns=["i", "x", "c", "n"])


def _service_timeline(fitter, **shape):
    def fit(d):
        log = _service_log(d)
        return fitter.fit_timeline(
            log["i"], log["x"], log["c"], log["n"], **shape
        )

    return fit


def _service_timeline_df(fitter, **shape):
    def fit(d):
        return fitter.fit_timeline_from_df(
            _service_log(d), "i", "x", "c", "n", **shape
        )

    return fit


def _service_ageing():
    out = []
    shapes = {
        "": {},
        "[power]": {"rate": "power", "fixed": {"p": 1.0}},
    }
    for base in CURE_LATENCIES:
        for label, shape in shapes.items():
            name = base + "ServiceAgeing"
            if label and name not in FAST_SERVICE:
                continue
            fitter = getattr(sp, name)
            out.append(
                Case(
                    name=name + label,
                    fitters=(f"surpyval.{name}",)
                    + (
                        (
                            "surpyval.ServiceAgeing",
                            "surpyval.ServiceAgeingFitter",
                        )
                        if name in FAST_SERVICE
                        else ()
                    ),
                    model_class="surpyval.ServiceAgeingModel",
                    interface=UNIVARIATE,
                    data=service_data,
                    fit=_service_fit(fitter, **shape),
                    functions=UNI_FUNCTIONS + ("qf",),
                    x=X_UNI,
                    paths={
                        "fit_from_df": _service_df(fitter, **shape),
                        "fit_timeline": _service_timeline(fitter, **shape),
                        "fit_timeline_from_df": _service_timeline_df(
                            fitter, **shape
                        ),
                    },
                    rows=("x", "services", "c", "n"),
                    times=("x", "services"),
                    draw=lambda m, s: m.random(15, 3.0, random_state=s),
                    explicit_seed=True,
                    slow=(
                        frozenset()
                        if name in FAST_SERVICE and not label
                        else REFIT_PROPERTIES
                    ),
                )
            )
    return out


# ---------------------------------------------------------------------------
# Bayesian fits (surpyval.bayes)
# ---------------------------------------------------------------------------
def _data_only(d):
    """The fixture without what is not data: a prior's time, which is
    rescaled with it."""
    return {k: v for k, v in d.items() if k != "prior_time"}


def _bayes_weibull(d):
    """The grid engine: a prior on the shape (unitless) and none (flat on
    the log scale) on the scale, so a change of time unit leaves it as it
    is."""
    return sp.Weibull.fit_bayes(
        **d, priors={"beta": sp.prior.around(2, between=(1.2, 4))}
    )


def _bayes_exponential(d):
    """The closed form: a Gamma prior on the rate whose second parameter
    is a time (``prior_time``, rescaled with the data)."""
    return sp.Exponential.fit_bayes(
        **_data_only(d),
        priors={
            "failure_rate": sp.Gamma.from_params(
                [2.0, float(np.asarray(d["prior_time"]))]
            )
        },
    )


def _bayes_paths(fit, fitter, priors):
    def from_df(d):
        df = pd.DataFrame({"x": d["x"], "c": d["c"], "n": d["n"]})
        return fitter.fit_bayes_from_df(
            df, x_col="x", c_col="c", n_col="n", priors=priors(d)
        )

    def from_data(d):
        return fitter.fit_bayes(
            sp.SurpyvalData(x=d["x"], c=d.get("c"), n=d.get("n")),
            priors=priors(d),
        )

    # (fit_from_df: the DataFrame path, fit_bayes_from_df)
    return {"fit_from_df": from_df, "fit_bayes(data)": from_data}


# A credible interval's own point is the posterior median (cri(x,
# point=True)); the estimate the sweeps compare with is the model's
# function, the posterior predictive, which is the posterior mean for sf,
# ff and df but not for hf: far past the data the predictive hazard falls
# below the hazards of most parameter values (the units that survive are
# those with low hazards), so containment does not hold for it, as it
# should not. cri(on="hf") is checked against its median in
# tests/bayes/test_fit_bayes.py. Not Wald intervals: they close onto the
# median, not the predictive (test_fit_bayes.py checks that).
_BAYES_BOUNDS = (
    Bound("cri", on=("sf", "ff", "Hf", "df"), wald=False),
    Bound("quantile_cri", point="qf", wald=False),
    Bound("param_cri", kind="param", wald=False),
    Bound("mean_cri", kind="summary", query=((),), wald=False),
)
_BAYES_EXCLUDE = {
    "convergence": "not an optimiser: the grid checks its own accuracy and "
    "refuses when it cannot reach it (tests/bayes/test_fit_bayes.py::"
    "test_starved_grid_refuses); a closed form has nothing to starve",
}


def _bayes():
    def weibull_priors(d):
        return {"beta": sp.prior.around(2, between=(1.2, 4))}

    def exponential_priors(d):
        return {
            "failure_rate": sp.Gamma.from_params(
                [2.0, float(np.asarray(d["prior_time"]))]
            )
        }

    def exponential_data():
        return {**uni_data(), "prior_time": 20.0}

    common = dict(
        model_class="surpyval.bayes.BayesianParametric",
        interface=UNIVARIATE,
        functions=UNI_FUNCTIONS + ("qf",),
        x=X_UNI,
        draw=lambda m, s: m.random(15, random_state=s),
        explicit_seed=True,
        exclude=dict(_BAYES_EXCLUDE),
    )
    return [
        Case(
            name="Weibull[bayes]",
            fitters=("surpyval.bayes.BayesianParametric",),
            data=uni_data,
            fit=_bayes_weibull,
            paths=_bayes_paths(_bayes_weibull, sp.Weibull, weibull_priors),
            rtol=1e-6,
            **common,
        ),
        Case(
            name="Exponential[bayes]",
            fitters=(),
            data=exponential_data,
            fit=_bayes_exponential,
            paths=_bayes_paths(
                _bayes_exponential, sp.Exponential, exponential_priors
            ),
            times=("x", "prior_time"),
            rtol=1e-9,
            **common,
        ),
    ]


# ---------------------------------------------------------------------------
# Bayesian fits of the recurrent-event processes (surpyval.recurrent.bayes)
# ---------------------------------------------------------------------------
def _bayes_hpp_priors(d):
    """A Gamma prior on the HPP's rate whose second parameter is a time
    (``prior_time``, rescaled with the data): the closed form."""
    return {
        "lambda": sp.Gamma.from_params(
            [2.0, float(np.asarray(d["prior_time"]))]
        )
    }


def _bayes_recurrence_fit(fitter, priors=None):
    def run(d):
        return fitter.fit_bayes(
            **_data_only(d), priors=None if priors is None else priors(d)
        )

    return run


def _bayes_recurrence_data_path(fitter, priors=None):
    """The fixture as an event-history container."""

    def run(d):
        data = handle_xicn(d["x"], d["i"], d["c"], d["n"])
        return fitter.fit_bayes(
            data, priors=None if priors is None else priors(d)
        )

    return run


#: A recurrent-event Bayesian fit's credible intervals: ``cri`` on every
#: function it takes, each parameter's, and the instantaneous MTBF now
#: (at the latest time observed) and at a later time.
_BAYES_RECURRENCE_BOUNDS = (
    Bound("cri", on=("cif", "iif", "mtbf"), wald=False),
    Bound("param_cri", kind="param", wald=False),
    Bound("mtbf_cri", kind="summary", query=((), (40.0,)), wald=False),
)
#: A proportional intensity fit's: the same, for one covariate set a call.
_BAYES_PI_BOUNDS = (
    Bound("cri", on=("cif", "iif", "mtbf"), wald=False),
    Bound("param_cri", kind="param", wald=False),
    Bound(
        "mtbf_cri",
        kind="summary",
        query=(([0.5],), ([1.0], 40.0)),
        wald=False,
    ),
)
#: Cause-specific fits': each cause's process, all causes together (4,000
#: joint draws, fixed seed) and each cause's parameters.
_BAYES_CAUSES_BOUNDS = (
    Bound("cri", on=("cif", "iif", "mtbf"), wald=False, per_cause=True),
    Bound("cri", on=("cif", "iif", "mtbf"), wald=False, label="cri[total]"),
    Bound(
        "param_cri",
        kind="summary",
        query=(("a", "alpha"), ("a", "beta"), ("b", "alpha"), ("b", "beta")),
        wald=False,
    ),
)
_BAYES_RECURRENCE_EXCLUDE = {
    "convergence": "not an optimiser: the grid checks its own accuracy and "
    "refuses when it cannot reach it, and a closed form has nothing to "
    "starve (tests/bayes/test_recurrent_bayes.py)",
    # (as for the maximum-likelihood fits of the same processes)
    "counts": "the xicn format refuses a count above 1 on an event row",
}


def _bayes_recurrent():
    def hpp_data():
        return {**recurrent_data(), "prior_time": 20.0}

    common = dict(
        model_class="surpyval.recurrent.BayesianRecurrence",
        interface=COUNTING,
        functions=("cif", "iif", "mtbf"),
        x=X_REC,
        rows=("x", "i", "c", "n"),
        explicit_seed=True,
        draw=lambda m, s: m.draw_models(3, random_state=s)[0].params,
        exclude=dict(_BAYES_RECURRENCE_EXCLUDE),
    )
    out = [
        # the grid, flat priors on the log scales (no time unit in them)
        Case(
            name="CrowAMSAA[bayes]",
            fitters=("surpyval.recurrent.BayesianRecurrence",),
            data=recurrent_data,
            fit=_bayes_recurrence_fit(rc.CrowAMSAA),
            paths={
                "fit(data)": _bayes_recurrence_data_path(rc.CrowAMSAA),
            },
            rtol=1e-6,
            **common,
        ),
        # the closed form
        Case(
            name="HPP[bayes]",
            fitters=(),
            data=hpp_data,
            fit=_bayes_recurrence_fit(rc.HPP, _bayes_hpp_priors),
            paths={
                "fit(data)": _bayes_recurrence_data_path(
                    rc.HPP, _bayes_hpp_priors
                ),
            },
            times=("x", "prior_time"),
            rtol=1e-9,
            **common,
        ),
        Case(
            name="ProportionalIntensityHPP[bayes]",
            fitters=("surpyval.recurrent.BayesianProportionalIntensity",),
            model_class="surpyval.recurrent.BayesianProportionalIntensity",
            interface=COUNTING_REGRESSION,
            data=functools.partial(recurrent_data, True),
            fit=lambda d: rc.ProportionalIntensityHPP.fit_bayes(**d),
            functions=("cif", "iif", "mtbf"),
            x=X_REC,
            Z=Z_REC,
            # one covariate set a call
            z_style="single",
            rows=("x", "Z", "i", "c", "n"),
            covariates="Z",
            drops_missing_covariate=False,
            coefficients=lambda m: np.asarray(m.params[1:]),
            # the baseline rate absorbs a constant
            intercept=True,
            explicit_seed=True,
            draw=lambda m, s: m.draw_models(3, random_state=s)[0].params,
            rtol=1e-6,
            exclude={
                **_BAYES_RECURRENCE_EXCLUDE,
                **{
                    key: "a column the data do not determine is refused, "
                    "naming its coefficient and saying to leave the column "
                    "out (a posterior along it would be its prior's), "
                    "not aliased"
                    for key in ("aliasing", "aliasing_constant")
                },
            },
        ),
        Case(
            name="CauseSpecificNHPP[bayes]",
            fitters=("surpyval.recurrent.BayesianCauseSpecific",),
            model_class="surpyval.recurrent.BayesianCauseSpecific",
            interface=COUNTING_CAUSES,
            data=functools.partial(recurrent_data, False, True),
            fit=lambda d: rc.CauseSpecificNHPP.fit_bayes(**d),
            # The total MTBF over the causes is a median of 4,000 joint
            # draws (fixed seeds, one a cause in order): a Monte Carlo
            # number, not a function the change of unit or of labels
            # keeps to 1e-6. Its interval is swept (cri[total]).
            functions=("cif", "iif"),
            event_functions=("cif", "iif", "mtbf"),
            events=("a", "b"),
            x=X_REC,
            rows=("x", "i", "c", "n", "e"),
            rtol=1e-6,
            exclude=dict(_BAYES_RECURRENCE_EXCLUDE),
        ),
    ]
    return out


# ---------------------------------------------------------------------------
# Bayesian fits of the renewal and imperfect-repair processes
# (surpyval.recurrent.renewal.bayes): the grid sliced along the repair
# parameter
# ---------------------------------------------------------------------------
#: A renewal process's credible intervals: each parameter's (each unit's
#: next-failure interval, a units-by-times matrix, is not swept; see
#: test_options.NOT_SWEPT).
_BAYES_RENEWAL_BOUNDS = (Bound("param_cri", kind="param", wald=False),)


def _bayes_renewals():
    out = []
    for name, kw in (
        ("GeneralizedRenewal", {}),
        ("GeneralizedOneRenewal", {}),
        ("ARA", {"m": 2}),
        ("ARI", {"m": 1}),
    ):
        fitter = getattr(rc, name)
        out.append(
            Case(
                name=f"{name}[bayes]",
                fitters=("surpyval.recurrent.renewal.bayes.BayesianRenewal",),
                model_class="surpyval.recurrent.renewal.bayes.BayesianRenewal",
                interface=COUNTING,
                data=recurrent_data,
                fit=functools.partial(_bayes_renewal_fit, fitter, kw),
                # The new system's MCF is simulated over posterior draws;
                # a fixed seed makes it a function.
                functions=("mcf",),
                call_kwargs={"draws": 20, "items": 10, "random_state": 1},
                x=X_REC,
                rows=("x", "i", "c", "n"),
                paths={
                    "fit(data)": functools.partial(
                        _bayes_renewal_data_path, fitter, kw
                    ),
                },
                explicit_seed=True,
                draw=lambda m, s: m.draw_models(3, random_state=s)[0].params,
                rtol=1e-6,
                exclude=dict(_BAYES_RECURRENCE_EXCLUDE),
            )
        )
    return out


def _bayes_renewal_fit(fitter, kw, d):
    return fitter.fit_bayes(**d, **kw)


def _bayes_renewal_data_path(fitter, kw, d):
    data = handle_xicn(d["x"], d["i"], d["c"], d["n"])
    return fitter.fit_bayes(data, **kw)


# ---------------------------------------------------------------------------
# Bayesian competing risks and multi-state models (compositions of the
# causes' or transitions' own Bayesian fits; the causes fitted together
# where failures are found in a window)
# ---------------------------------------------------------------------------
#: A Bayesian competing-risks fit's credible intervals (4,000 joint draws,
#: or 1,024 at a regression's covariate row; fixed seeds): each cause's
#: incidence, the all-cause survival and failure probability, the
#: all-cause B-life, and each cause's parameters.
_BAYES_CR_BOUNDS = (
    Bound("cri", on=("cif",), wald=False, per_cause=True, label="cri[cif]"),
    Bound("cri", on=("sf", "ff"), wald=False, label="cri[all-cause]"),
    Bound("quantile_cri", point="qf", wald=False),
    Bound(
        "param_cri",
        kind="summary",
        query=(("a", "failure_rate"), ("b", "failure_rate")),
        wald=False,
    ),
)
#: A Bayesian competing-risks regression's: the same at the first
#: covariate row, and each cause's coefficient.
_BAYES_CRR_BOUNDS = _BAYES_CR_BOUNDS[:3] + (
    # (a coefficient may be negative: no range to stay in)
    Bound(
        "param_cri",
        kind="summary",
        query=(("a", "coef_0"), ("b", "coef_0")),
        wald=False,
        in_range=False,
        label="param_cri[coef]",
    ),
    Bound(
        "param_cri",
        kind="summary",
        query=(("a", "beta"),),
        wald=False,
    ),
)
#: A Bayesian multi-state fit's: each state's occupation probability and
#: expected time in it, over 1,000 joint draws.
_BAYES_MS_BOUNDS = (
    Bound(
        "occupancy_cri",
        point="occupancy",
        wald=False,
        per_cause=True,
        label="occupancy_cri",
    ),
    Bound(
        "length_of_stay_cri",
        point="length_of_stay",
        wald=False,
        per_cause=True,
        in_range=False,
        label="length_of_stay_cri",
    ),
    Bound(
        "param_cri",
        kind="summary",
        query=((("healthy", "ill"), "failure_rate"),),
        wald=False,
    ),
)
_BAYES_MSR_BOUNDS = _BAYES_MS_BOUNDS[:2] + (
    # (a coefficient may be negative: no range to stay in)
    Bound(
        "param_cri",
        kind="summary",
        query=((("healthy", "ill"), "z0"),),
        wald=False,
        in_range=False,
    ),
)
_BAYES_COMPOSITION_EXCLUDE = {
    "convergence": "not an optimiser: each cause's (transition's) "
    "posterior is its distribution's or regression's own fit_bayes, whose "
    "engines check their own accuracy (tests/bayes/test_fit_bayes.py, "
    "tests/bayes/test_laplace.py); a joint fit's grid refuses as theirs",
}


def _pcr_bayes(d, **kw):
    return cr.ParametricCompetingRisks.fit_bayes(**d, **kw)


def _bayes_competing_risks():
    interval_data = next(
        c.data
        for c in _competing_risks()
        if c.name == "ParametricCompetingRisks[interval]"
    )
    causes = dict(
        interface=CAUSES,
        functions=("sf", "ff", "Hf", "hf", "df", "qf"),
        event_functions=("cif",),
        events=("a", "b"),
        x=X_CR,
        rtol=1e-6,
        exclude=dict(_BAYES_COMPOSITION_EXCLUDE),
    )
    model_class = (
        "surpyval.univariate.competing_risks.parametric.bayes"
        ".BayesianCompetingRisks"
    )
    return [
        # a cause at a time, the grid of each Weibull
        Case(
            name="ParametricCompetingRisks[bayes]",
            fitters=(model_class,),
            model_class=model_class,
            data=cr_data,
            # (Exponential causes: a one-parameter grid each, so that
            # the suite's many refits stay quick; the Weibull grids are
            # checked in tests/bayes/test_competing_risks_bayes.py)
            fit=functools.partial(_pcr_bayes, dist=sp.Exponential),
            rows=("x", "e", "n"),
            **causes,
        ),
        # failures found in a window: both causes together on one grid
        Case(
            name="ParametricCompetingRisks[interval, bayes]",
            fitters=(),
            model_class=model_class,
            data=interval_data,
            fit=functools.partial(_pcr_bayes, dist=sp.Exponential),
            rows=("x", "c", "e", "n"),
            # (each incidence a mean over the joint grid's 42,000 points)
            slow=REFIT_PROPERTIES,
            **causes,
        ),
        Case(
            name="ParametricCompetingRisksRegression[bayes]",
            fitters=(
                "surpyval.univariate.competing_risks.regression.bayes"
                ".BayesianCompetingRisksRegression",
            ),
            model_class=(
                "surpyval.univariate.competing_risks.regression.bayes"
                ".BayesianCompetingRisksRegression"
            ),
            interface=CAUSES_REGRESSION,
            data=functools.partial(cr_data, True),
            fit=lambda d: cr.ParametricCompetingRisksRegression.fit_bayes(**d),
            functions=("sf", "ff"),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_CR,
            Z=Z_CR,
            # one covariate row a call
            z_style="single",
            rows=("x", "Z", "e", "n"),
            covariates="Z",
            coefficients=lambda m: np.array(
                [
                    np.asarray(m.models[k].params, dtype=float)[2:]
                    for k in m.causes
                ]
            ),
            intercept=True,
            rtol=1e-6,
            exclude={
                **_BAYES_COMPOSITION_EXCLUDE,
                **{
                    key: "a column the data do not determine is refused "
                    "by each cause's regression fit_bayes, naming its "
                    "coefficient, not aliased"
                    for key in ("aliasing", "aliasing_constant")
                },
            },
        ),
    ]


def _bayes_multistate():
    common = dict(
        functions=(),
        event_functions=("occupancy",),
        events=_MS_STATES,
        times=("x", "tl"),
        rtol=1e-6,
        exclude=dict(_BAYES_COMPOSITION_EXCLUDE),
    )
    return [
        Case(
            name="ParametricMultiState[bayes]",
            fitters=("surpyval.multistate.bayes.BayesianMultiState",),
            model_class="surpyval.multistate.bayes.BayesianMultiState",
            interface=STATES,
            data=ms_data,
            fit=lambda d: ms.ParametricMultiState.fit_bayes(
                **d, dist=sp.Exponential
            ),
            x=X_MS,
            rows=("x", "e", "state", "tl", "n"),
            **common,
        ),
        Case(
            name="ParametricMultiStateRegression[bayes]",
            fitters=(
                "surpyval.multistate.bayes.BayesianMultiStateRegression",
            ),
            model_class=(
                "surpyval.multistate.bayes.BayesianMultiStateRegression"
            ),
            interface=STATES_REGRESSION,
            data=functools.partial(ms_data, True),
            fit=lambda d: ms.ParametricMultiStateRegression.fit_bayes(
                **d, model=sp.ExponentialPH
            ),
            x=X_MSR,
            Z=Z_MS,
            z_style="single",
            rows=("x", "Z", "e", "state", "tl", "n"),
            covariates="Z",
            drops_missing_covariate=False,
            coefficients=lambda m: np.array(
                [
                    np.asarray(f.params, dtype=float)[1:]
                    for f in m.models.values()
                ]
            ),
            intercept=True,
            **{
                **common,
                "exclude": {
                    **_BAYES_COMPOSITION_EXCLUDE,
                    **{
                        key: "a column the data do not determine is "
                        "refused by each transition's regression "
                        "fit_bayes, naming its coefficient, not aliased"
                        for key in ("aliasing", "aliasing_constant")
                    },
                },
            },
        ),
    ]


def _bayes_regression_fit(d, fitter=None):
    """A Bayesian regression fit (the Laplace engine), Weibull
    proportional hazards unless ``fitter`` is given: a prior on the shape
    where the baseline has one, the default on the coefficients."""
    fitter = sp.WeibullPH if fitter is None else fitter
    priors = (
        None
        if fitter is sp.ExponentialAH
        else {"beta": sp.prior.around(2, between=(1.2, 4))}
    )
    return fitter.fit_bayes(**d, priors=priors)


def _bayes_regression_df(d, fitter=None):
    fitter = sp.WeibullPH if fitter is None else fitter
    cols = [f"z{k}" for k in range(d["Z"].shape[1])]
    df = pd.DataFrame(d["Z"], columns=cols)
    df["x"], df["c"], df["n"] = d["x"], d["c"], d["n"]
    priors = (
        None
        if fitter is sp.ExponentialAH
        else {"beta": sp.prior.around(2, between=(1.2, 4))}
    )
    return fitter.fit_bayes_from_df(
        df,
        x_col="x",
        Z_cols=cols,
        c_col="c",
        n_col="n",
        priors=priors,
    )


#: A Bayesian regression's credible intervals (as the distributions':
#: no ``mean_cri``, and the hazard's is not swept, for the reason given at
#: ``_BAYES_BOUNDS``).
_BAYES_REGRESSION_BOUNDS = (
    Bound("cri", on=("sf", "ff", "Hf", "df"), wald=False),
    Bound("quantile_cri", point="qf", wald=False),
    Bound("param_cri", kind="param", wald=False),
)


def _bayes_cure_fit(d):
    """A Bayesian Weibull mixture-cure regression (the Laplace engine):
    the default priors on the coefficients."""
    return sp.WeibullMixtureCure.fit_bayes(**d)


def _bayes_cure_df(d):
    cols = [f"z{k}" for k in range(d["Z"].shape[1])]
    df = pd.DataFrame(d["Z"], columns=cols)
    df["x"], df["c"], df["n"] = d["x"], d["c"], d["n"]
    return sp.WeibullMixtureCure.fit_bayes_from_df(
        df, x_col="x", Z_cols=cols, c_col="c", n_col="n"
    )


#: A Bayesian Cox fit's credible intervals: of the predictive functions
#: it has (no density or hazard: with a height for every interval they
#: are the grid's, not the data's), of a quantile and of a coefficient.
_BAYES_COX_BOUNDS = (
    Bound("cri", on=("sf", "ff", "Hf"), wald=False),
    Bound("quantile_cri", point="qf", wald=False),
    Bound("param_cri", kind="param", wald=False),
)


def _bayes_cox_fit(d):
    """A Bayesian Cox fit with its defaults (two coefficients: the grid
    engine)."""
    return sp.CoxPH.fit_bayes(**d)


def _bayes_cox_df(d):
    cols = [f"z{k}" for k in range(d["Z"].shape[1])]
    df = pd.DataFrame(d["Z"], columns=cols)
    df["x"], df["c"], df["n"] = d["x"], d["c"], d["n"]
    return sp.CoxPH.fit_bayes_from_df(
        df, x_col="x", Z_cols=cols, c_col="c", n_col="n"
    )


def _bayes_distributional_fit(d, fitter):
    """A Bayesian fit of a regression with covariates on every parameter
    (the Laplace engine), with the default priors."""
    return fitter.fit_bayes(**d)


def _bayes_distributional_df(d, fitter):
    cols = [f"z{k}" for k in range(d["Z"].shape[1])]
    df = pd.DataFrame(d["Z"], columns=cols)
    df["x"], df["c"], df["n"] = d["x"], d["c"], d["n"]
    return fitter.fit_bayes_from_df(
        df, x_col="x", Z_cols=cols, c_col="c", n_col="n"
    )


#: What a Bayesian regression's case leaves out, with the reason.
_BAYES_REGRESSION_EXCLUDE = {
    "convergence": "not an optimiser: the Laplace engine "
    "refuses where the posterior has no peak, and checks its "
    "normal against the exact posterior "
    "(tests/bayes/test_laplace.py)",
    **{
        key: "a column the data do not determine is refused, "
        "naming its coefficient and saying to leave the column "
        "out (a posterior along it would be its prior's), "
        "not aliased"
        for key in ("aliasing", "aliasing_constant")
    },
}


def _bayes_distributional():
    """The regressions with covariates on every parameter that the
    Laplace engine carries beside the mixture-cure regression, each on
    its maximum-likelihood case's fixture."""
    out = []
    for name, fitter, data, result, coefficients in (
        (
            "WeibullDistributional",
            sp.WeibullDistributional,
            reg_data,
            "surpyval.bayes.BayesianRegression",
            _distributional_coefficients,
        ),
        (
            "WeibullZeroInflated",
            sp.WeibullZeroInflated,
            zi_reg_data,
            "surpyval.bayes.regression.BayesianZeroInflated",
            _cure_coefficients,
        ),
        (
            "WeibullPromotionTimeCure",
            sp.WeibullPromotionTimeCure,
            cure_data,
            "surpyval.bayes.regression.BayesianMixtureCure",
            _cure_coefficients,
        ),
    ):
        out.append(
            regression(
                f"{name}[bayes]",
                fitter,
                data=data,
                fitters=(result,),
                model_class=result,
                fit=functools.partial(
                    _bayes_distributional_fit, fitter=fitter
                ),
                paths={
                    "fit_from_df": functools.partial(
                        _bayes_distributional_df, fitter=fitter
                    )
                },
                rtol=1e-6,
                slow=REFIT_PROPERTIES,
                coefficients=coefficients,
                intercept=True,
                exclude=dict(_BAYES_REGRESSION_EXCLUDE),
            )
        )
    return out


#: The spline regression of the Bayesian case: two degrees of freedom
#: (one internal knot) on the regression fixture's 40 rows.
_BAYES_SPLINE = sp.RoystonParmarRegression(df=2)


def _bayes_spline_fit(d):
    """A Bayesian Royston-Parmar fit without covariates (the Laplace
    engine, its draws reweighted): two degrees of freedom."""
    return sp.RoystonParmar.fit_bayes(**d, df=2)


def _bayes_spline_df(d):
    df = pd.DataFrame({"x": d["x"], "c": d["c"], "n": d["n"]})
    return sp.RoystonParmar.fit_bayes_from_df(
        df, x_col="x", c_col="c", n_col="n", df=2
    )


def _bayes_spline_data(d):
    return sp.RoystonParmar.fit_bayes(
        sp.SurpyvalData(x=d["x"], c=d.get("c"), n=d.get("n")), df=2
    )


def _bayes_spline():
    """The Royston-Parmar model's Bayesian fits: without covariates, and
    the proportional hazards regression."""
    return [
        Case(
            name="RoystonParmar[bayes]",
            fitters=("surpyval.bayes.spline.BayesianRoystonParmar",),
            model_class="surpyval.bayes.spline.BayesianRoystonParmar",
            interface=UNIVARIATE,
            data=uni_data,
            fit=_bayes_spline_fit,
            paths={
                "fit_from_df": _bayes_spline_df,
                "fit_bayes(data)": _bayes_spline_data,
            },
            functions=UNI_FUNCTIONS + ("qf",),
            x=X_UNI,
            draw=lambda m, s: m.random(15, random_state=s),
            explicit_seed=True,
            rtol=1e-6,
            exclude={
                "convergence": _BAYES_REGRESSION_EXCLUDE["convergence"],
            },
        ),
        regression(
            "RoystonParmarPH[bayes]",
            _BAYES_SPLINE,
            fitters=("surpyval.bayes.BayesianRegression",),
            model_class="surpyval.bayes.BayesianRegression",
            fit=functools.partial(
                _bayes_distributional_fit, fitter=_BAYES_SPLINE
            ),
            paths={
                "fit_from_df": functools.partial(
                    _bayes_distributional_df, fitter=_BAYES_SPLINE
                )
            },
            rtol=1e-6,
            slow=REFIT_PROPERTIES,
            intercept=True,
            exclude=dict(_BAYES_REGRESSION_EXCLUDE),
        ),
    ]


#: A Bayesian fit to states seen at visits: one posterior over every
#: transition's parameters (as ``_BAYES_MS_BOUNDS``).
_BAYES_PANEL_BOUNDS = _BAYES_MS_BOUNDS
_BAYES_PANEL_REG_BOUNDS = _BAYES_MSR_BOUNDS
#: The Bayesian Jelinski-Moranda model's, a sum over whole numbers of
#: faults, and the Bayesian Littlewood-Verrall model's.
_BAYES_JM_BOUNDS = (
    Bound("cri", on=("cif", "iif"), wald=False),
    Bound("param_cri", kind="param", wald=False),
    Bound("remaining_faults_cri", kind="summary", query=((),), wald=False),
    Bound("current_rate_cri", kind="summary", query=((),), wald=False),
    Bound("quantile_cri", kind="summary", query=((0.5,),), wald=False),
)
#: The Bayesian fit of a fleet of degradation paths'; the remaining life
#: is of a unit with three readings, one of the fleet's.
_BAYES_PATHS_BOUNDS = (
    Bound("cri", on=("sf", "ff"), wald=False),
    Bound("param_cri", kind="param", wald=False),
    Bound("quantile_cri", kind="summary", query=((0.5,),), wald=False),
    Bound(
        "predict_rul",
        kind="rul",
        kwargs={"n_samples": 4000, "random_state": 1},
        sides=False,
        in_range=False,
        query=((path_data()["x"][:3], path_data()["y"][:3]),),
        rtol=1e-2,
    ),
)
_BAYES_LV_BOUNDS = (
    Bound("cri", on=("next_failure_sf",), wald=False),
    Bound("param_cri", kind="param", wald=False, in_range=False),
    Bound("current_rate_cri", kind="summary", query=((),), wald=False),
    Bound("quantile_cri", kind="summary", query=((0.5,),), wald=False),
)


def _bayes_panel():
    """The parametric panel models' Bayesian fits, on the
    maximum-likelihood cases' visits (exponential transitions, whose rates
    a unit can come back from need priors: ``prior_time`` is a time,
    rescaled with the data)."""

    def data(with_Z=False):
        return {**panel_data(with_Z), "prior_time": 1.0}

    def priors(d):
        unit = float(np.asarray(d["prior_time"]))
        effect = {}
        z = np.ravel(np.asarray(d.get("Z", []), dtype=float))
        z = z[np.isfinite(z)]
        if z.size and np.ptp(z) > 0:
            # (a log hazard ratio within 1 of 0 over the covariate's range:
            # one level of it is not seen to make every move, so the
            # default prior, which is wide, leaves a long tail)
            name = str(getattr(d["Z"], "columns", ["z0"])[0])
            most = 1.0 / float(np.ptp(z))
            effect = {name: sp.prior.between(-most, most)}
        # (fourteen units: priors that say something, without which the
        # posterior is too skewed and the fit is refused)
        return {
            "failure_rate": sp.prior.between(0.1 / unit, 1.0 / unit),
            **effect,
        }

    def options(d):
        held = ("transitions", "censored", "exact_entry")
        return {**{k: d[k] for k in held}, "priors": priors(d)}

    def frame(d):
        df = pd.DataFrame({"x": d["x"], "s": d["s"], "i": d["i"]})
        if "Z" in d:
            df["z0"] = d["Z"][:, 0]
        return df

    common = dict(
        functions=(),
        event_functions=("occupancy",),
        events=_MS_STATES,
        x=X_PANEL,
        times=("x", "prior_time"),
        rtol=1e-5,
        slow=REFIT_PROPERTIES,
        exclude={
            "counts": _PANEL_EXCLUDE["counts"],
            "convergence": "a posterior: the Laplace engine's checks against "
            "the exact posterior refuse a poor one "
            "(tests/multistate/test_parametric_panel_bayes.py)",
        },
    )
    name = "surpyval.multistate.panel_bayes.BayesianPanelMultiState"
    return [
        Case(
            name="ParametricPanelMultiState[bayes]",
            fitters=(name,),
            model_class=name,
            interface=STATES,
            data=data,
            fit=lambda d: ms.ParametricPanelMultiState.fit_bayes(
                **_data_only(d), dist=sp.Exponential, priors=priors(d)
            ),
            rows=("x", "s", "i"),
            paths={
                "fit_from_df": lambda d: (
                    ms.ParametricPanelMultiState.fit_bayes_from_df(
                        frame(d),
                        "x",
                        "s",
                        "i",
                        dist=sp.Exponential,
                        **options(d),
                    )
                )
            },
            **common,
        ),
        Case(
            name="ParametricPanelMultiStateRegression[bayes]",
            fitters=(name + "Regression",),
            model_class=name + "Regression",
            interface=STATES_REGRESSION,
            data=functools.partial(data, True),
            fit=lambda d: ms.ParametricPanelMultiStateRegression.fit_bayes(
                **_data_only(d), model=sp.ExponentialPH, priors=priors(d)
            ),
            Z=Z_MS[: X_PANEL.size],
            z_style="single",
            rows=("x", "Z", "s", "i"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={
                "fit_from_df": lambda d: (
                    ms.ParametricPanelMultiStateRegression.fit_bayes_from_df(
                        frame(d),
                        "x",
                        ["z0"],
                        "s",
                        "i",
                        model=sp.ExponentialPH,
                        **options(d),
                    )
                )
            },
            coefficients=lambda m: np.asarray(m.params, dtype=float)[1::2],
            intercept=True,
            **{
                **common,
                "exclude": {
                    **common["exclude"],
                    **{
                        key: "a column the data do not determine is refused, "
                        "naming its coefficient, not aliased"
                        for key in ("aliasing", "aliasing_constant")
                    },
                },
            },
        ),
    ]


def _bayes_degradation():
    """The Bayesian fit of a fleet of degradation paths, with its default
    priors."""
    path = "surpyval.degradation.path_bayes.BayesianDegradation"
    fitter = dg.DegradationAnalysis
    readings = {
        "fit(measurements)": lambda d: fitter.fit_bayes(
            _readings(d), threshold=150.0
        )
    }
    return [
        Case(
            name="DegradationAnalysis[bayes]",
            fitters=(path,),
            model_class=path,
            interface=UNIVARIATE,
            data=path_data,
            fit=lambda d: fitter.fit_bayes(**d, threshold=150.0),
            functions=("sf", "ff", "qf"),
            x=X_PATH,
            rows=("x", "y", "i"),
            paths={
                "fit_from_df": lambda d: fitter.fit_bayes_from_df(
                    pd.DataFrame(d), threshold=150.0
                ),
                **readings,
            },
            exclude={
                "counts": "degradation readings carry no counts",
                "convergence": "not an optimiser: the lattice checks its own "
                "accuracy and refuses when it cannot reach it",
            },
            rtol=1e-5,
        )
    ]


def _bayes_software():
    """The software reliability models' Bayesian fits, on the
    maximum-likelihood cases' campaigns; the priors have no unit."""

    def case(name, fitter, model, data, functions, priors, why):
        def fit(d):
            return fitter.fit_bayes(**d, priors=priors)

        def from_df(d):
            return fitter.fit_bayes_from_df(
                pd.DataFrame(d), x_col="x", c_col="c", priors=priors
            )

        path = f"surpyval.recurrent.software.bayes.{model}"
        return Case(
            name=f"{name}[bayes]",
            fitters=(path,),
            model_class=path,
            interface=COUNTING,
            data=data,
            fit=fit,
            functions=functions,
            x=X_REC,
            rows=("x", "c"),
            paths={"fit_from_df": from_df},
            exclude={
                "convergence": why,
                "counts": "a campaign's failures each have a time of their "
                "own; the model takes no counts",
            },
            rtol=1e-5,
        )

    return [
        case(
            "JelinskiMoranda",
            rc.JelinskiMoranda,
            "BayesianJelinskiMoranda",
            campaign_data,
            ("cif", "iif"),
            {"N": sp.prior.between(12, 60)},
            "no search to starve: a sum over the whole numbers of faults",
        ),
        case(
            "LittlewoodVerrall",
            rc.LittlewoodVerrall,
            "BayesianLittlewoodVerrall",
            scattered_campaign_data,
            ("next_failure_sf",),
            {"alpha": sp.prior.between(1, 11)},
            "not an optimiser: the grid checks its own accuracy and refuses "
            "when it cannot reach it",
        ),
    ]


def _bayes_frailty_fit(d):
    """A Bayesian Weibull shared-frailty regression (the Laplace engine,
    its draws reweighted), with the default priors."""
    return sp.WeibullFrailty.fit_bayes(**d)


def _bayes_frailty_df(d):
    df = pd.DataFrame(d["Z"], columns=["z0", "z1"])
    df["x"], df["c"], df["n"] = d["x"], d["c"], d["n"]
    df["g"] = d["groups"]
    return sp.WeibullFrailty.fit_bayes_from_df(
        df, x_col="x", group_col="g", Z_cols=["z0", "z1"], c_col="c", n_col="n"
    )


def _bayes_frailty():
    """The parametric shared-frailty regression's Bayesian fit, on the
    maximum-likelihood case's grouped fixture."""
    return [
        regression(
            "WeibullFrailty[bayes]",
            sp.WeibullFrailty,
            data=grouped_reg_data,
            fitters=("surpyval.bayes.frailty.BayesianFrailty",),
            model_class="surpyval.bayes.frailty.BayesianFrailty",
            rows=("x", "Z", "c", "n", "groups"),
            labels=("groups",),
            fit=_bayes_frailty_fit,
            paths={"fit_from_df": _bayes_frailty_df},
            rtol=1e-6,
            slow=REFIT_PROPERTIES,
            coefficients=lambda m: np.asarray(m.params, dtype=float)[
                m.k_dist : -1
            ],
            intercept=True,
            draw=None,
            exclude={
                **_BAYES_REGRESSION_EXCLUDE,
                "random_sf": "a Bayesian frailty fit draws no lives (the "
                "maximum-likelihood frailty model has no random either)",
            },
        )
    ]


def _bayes_regression():
    return [
        *_bayes_distributional(),
        *_bayes_spline(),
        *_bayes_frailty(),
        regression(
            "CoxPH[bayes]",
            sp.CoxPH,
            fitters=("surpyval.bayes.BayesianCox",),
            model_class="surpyval.bayes.BayesianCox",
            fit=_bayes_cox_fit,
            functions=("sf", "ff", "Hf"),
            # (every time within the grid: the fixture's largest time is
            # 16.977, after which every function holds its value there,
            # tested in test_outside_data.py; and none where
            # survival is all but 0, 0.002 at 15 for the last row, where
            # its posterior is so skewed that its mean, the predictive,
            # is above its 90% point)
            x=np.array([0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0]),
            paths={"fit_from_df": _bayes_cox_df},
            rtol=1e-6,
            coefficients=_beta,
            exclude={
                "random_sf": "the test evaluates ff at each of its 20,000 "
                "draws, and the predictive ff is a closed form averaged "
                "over every point of the grid engine's lattice (33,862 on "
                "this fixture) at each time: about 1 MB a time, some 19 "
                "GB here; 20,000 draws are checked against ff at every "
                "draw, with the same band, on a fit whose lattice has "
                "7,631 points (test_quantiles_invert_the_predictive in "
                "tests/bayes/test_cox_bayes.py)",
                "convergence": "not an optimiser: the grid checks its own "
                "accuracy and refuses when it cannot reach it, and the "
                "Laplace engine checks its normal against the exact "
                "posterior (tests/bayes/test_cox_bayes.py)",
                **{
                    key: "a column the data do not determine is refused, "
                    "naming its coefficient and saying to leave the column "
                    "out (a posterior along it would be its prior's), "
                    "not aliased"
                    for key in ("aliasing", "aliasing_constant")
                },
            },
        ),
        regression(
            "WeibullMixtureCure[bayes]",
            sp.WeibullMixtureCure,
            data=cure_data,
            fitters=("surpyval.bayes.regression.BayesianMixtureCure",),
            model_class="surpyval.bayes.regression.BayesianMixtureCure",
            fit=_bayes_cure_fit,
            paths={"fit_from_df": _bayes_cure_df},
            rtol=1e-6,
            slow=REFIT_PROPERTIES,
            coefficients=_cure_coefficients,
            intercept=True,
            exclude={
                "convergence": "not an optimiser: the Laplace engine "
                "refuses where the posterior has no peak, and checks its "
                "normal against the exact posterior "
                "(tests/bayes/test_laplace.py)",
                **{
                    key: "a column the data do not determine is refused, "
                    "naming its coefficient and saying to leave the column "
                    "out (a posterior along it would be its prior's), "
                    "not aliased"
                    for key in ("aliasing", "aliasing_constant")
                },
            },
        ),
        regression(
            "WeibullPH[bayes]",
            sp.WeibullPH,
            fitters=("surpyval.bayes.BayesianRegression",),
            model_class="surpyval.bayes.BayesianRegression",
            fit=_bayes_regression_fit,
            paths={"fit_from_df": _bayes_regression_df},
            rtol=1e-6,
            slow=REFIT_PROPERTIES,
            exclude={
                "convergence": "not an optimiser: the Laplace engine "
                "refuses where the posterior has no peak, and checks its "
                "normal against the exact posterior "
                "(tests/bayes/test_laplace.py)",
                **{
                    key: "a column the data do not determine is refused, "
                    "naming its coefficient and saying to leave the column "
                    "out (a posterior along it would be its prior's), "
                    "not aliased"
                    for key in ("aliasing", "aliasing_constant")
                },
            },
        ),
        # The other families the Laplace engine carries: a log odds
        # ratio, and a hazard added per unit of the covariate.
        regression(
            "WeibullPO[bayes]",
            sp.WeibullPO,
            fitters=("surpyval.bayes.BayesianRegression",),
            model_class="surpyval.bayes.BayesianRegression",
            fit=functools.partial(_bayes_regression_fit, fitter=sp.WeibullPO),
            paths={
                "fit_from_df": functools.partial(
                    _bayes_regression_df, fitter=sp.WeibullPO
                )
            },
            rtol=1e-6,
            slow=REFIT_PROPERTIES,
            exclude={
                "convergence": "not an optimiser: the Laplace engine "
                "refuses where the posterior has no peak, and checks its "
                "normal against the exact posterior "
                "(tests/bayes/test_laplace.py)",
                **{
                    key: "a column the data do not determine is refused, "
                    "naming its coefficient and saying to leave the column "
                    "out (a posterior along it would be its prior's), "
                    "not aliased"
                    for key in ("aliasing", "aliasing_constant")
                },
            },
        ),
        regression(
            "ExponentialAH[bayes]",
            sp.ExponentialAH,
            fitters=("surpyval.bayes.BayesianRegression",),
            model_class="surpyval.bayes.BayesianRegression",
            fit=functools.partial(
                _bayes_regression_fit, fitter=sp.ExponentialAH
            ),
            paths={
                "fit_from_df": functools.partial(
                    _bayes_regression_df, fitter=sp.ExponentialAH
                )
            },
            rtol=1e-6,
            slow=REFIT_PROPERTIES,
            exclude={
                "convergence": "not an optimiser: the Laplace engine "
                "refuses where the posterior has no peak, and checks its "
                "normal against the exact posterior "
                "(tests/bayes/test_laplace.py)",
                **{
                    key: "a column the data do not determine is refused, "
                    "naming its coefficient and saying to leave the column "
                    "out (a posterior along it would be its prior's), "
                    "not aliased"
                    for key in ("aliasing", "aliasing_constant")
                },
            },
        ),
    ]


# ---------------------------------------------------------------------------
# Landmark supermodels: dynamic prediction from a landmark s
# ---------------------------------------------------------------------------
#: The landmark the conformance queries predict from (inside X_REG).
LANDMARK_S = 2.0


def _landmark_data():
    """The regression fixture, with the landmarks 0, 2 and 4 and a window
    of 20 (every query time of X_REG is within 2 + 20)."""
    return {**reg_data(), "at": np.array([0.0, 2.0, 4.0]), "horizon": 20.0}


def _landmark_fit(d):
    landmarks = {k: d[k] for k in ("at", "horizon")}
    life = sp.SurpyvalData(
        **{k: v for k, v in d.items() if k not in landmarks}
    )
    return sp.LandmarkCox.fit(life, **landmarks, degree=1)


def _landmark():
    """The stratified supermodel, queried by its dynamic ``sf``, ``ff``
    and ``Hf`` from the landmark ``s = 2`` (1 and 0 before it)."""
    return [
        regression(
            "LandmarkCox",
            sp.LandmarkCox,
            fitters=("surpyval.LandmarkCox",),
            model_class="surpyval.LandmarkCox",
            data=_landmark_data,
            fit=_landmark_fit,
            functions=("sf", "ff", "Hf"),
            paths={
                "fit_from_df": lambda d: sp.LandmarkCox.fit_from_df(
                    pd.DataFrame(
                        {
                            "x": d["x"],
                            "c": d["c"],
                            "n": d.get("n", np.ones(len(d["x"]), int)),
                            "z0": d["Z"][:, 0],
                            "z1": d["Z"][:, 1],
                        }
                    ),
                    x_col="x",
                    c_col="c",
                    n_col="n",
                    Z_cols=["z0", "z1"],
                    at=d["at"],
                    horizon=d["horizon"],
                    degree=1,
                )
            },
            times=("x", "at", "horizon"),
            call_kwargs={"s": LANDMARK_S},
            call_times=("s",),
            drops_missing_covariate=False,
            coefficients=lambda m: m.params[: len(m.feature_names)],
            draw=None,
            exclude={
                "random_sf": "a dynamic prediction has no random(): it is "
                "a probability over a window, not a lifetime model",
                "df_hf_sf": "the baseline is a step function (a Cox "
                "model's): no density or hazard",
                "maximum": "the fit is CoxPH's on the stacked landmark "
                "data, whose maximum the CoxPH case checks",
                "comparison": "no likelihood of its own: the stacked rows "
                "repeat units, so a pseudo-likelihood's AIC would mislead",
                "convergence": "the fit is CoxPH's on the stacked landmark "
                "data, with no search or start of its own; CoxPH's starved "
                "fits are checked by its case",
            },
        )
    ]


# ---------------------------------------------------------------------------
# Panel counts (recurrent events counted at inspections)
# ---------------------------------------------------------------------------
def _panel_count():
    def mcf_from_df(d):
        df = pd.DataFrame({"x": d["x"], "n": d["n"], "i": d["i"]})
        return rc.PanelCountMCF.fit_from_df(df, "x", "n", i_col="i")

    def reg_from_df(d):
        df = pd.DataFrame(
            {"x": d["x"], "n": d["n"], "i": d["i"], "z": d["Z"][:, 0]}
        )
        return rc.PanelCountRegression.fit_from_df(
            df, "x", ["z"], "n", i_col="i"
        )

    def cause_mcf_from_df(d):
        return rc.CauseSpecificPanelCountMCF.fit_from_df(
            pd.DataFrame(d), "x", "n", i_col="i", e_col="e"
        )

    def cause_reg_from_df(d):
        df = pd.DataFrame({**d, "Z": d["Z"][:, 0]})
        return rc.CauseSpecificPanelCountRegression.fit_from_df(
            df, "x", ["Z"], "n", i_col="i", e_col="e"
        )

    counts = (
        "n is the number of events found at an inspection, not a "
        "frequency: a row with n = 2 is not two rows"
    )
    return [
        Case(
            name="PanelCountMCF",
            fitters=("surpyval.recurrent.PanelCountMCF",),
            model_class="surpyval.recurrent.PanelCountMCF",
            interface=COUNTING,
            data=panel_count_data,
            fit=_fit(rc.PanelCountMCF),
            functions=("mcf",),
            x=X_REC,
            rows=("x", "n", "i"),
            paths={"fit_from_df": mcf_from_df},
            rtol=1e-7,
            exclude={"counts": counts},
        ),
        Case(
            name="PanelCountRegression",
            fitters=("surpyval.recurrent.PanelCountRegression",),
            model_class="surpyval.recurrent.PanelCountRegression",
            interface=COUNTING_REGRESSION,
            data=functools.partial(panel_count_data, True),
            fit=_fit(rc.PanelCountRegression),
            functions=("mcf",),
            x=X_REC,
            Z=Z_REC,
            z_style="single",
            rows=("x", "Z", "n", "i"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={"fit_from_df": reg_from_df},
            coefficients=lambda m: m.params,
            # The unspecified baseline absorbs a constant.
            intercept=True,
            rtol=1e-6,
            exclude={"counts": counts},
        ),
        Case(
            name="CauseSpecificPanelCountMCF",
            fitters=("surpyval.recurrent.CauseSpecificPanelCountMCF",),
            model_class="surpyval.recurrent.CauseSpecificPanelCountMCF",
            interface=COUNTING_CAUSES,
            data=panel_causes_data,
            fit=_fit(rc.CauseSpecificPanelCountMCF),
            functions=("total_mcf",),
            event_functions=("mcf",),
            events=("a", "b"),
            x=X_REC,
            rows=("x", "n", "i", "e"),
            paths={"fit_from_df": cause_mcf_from_df},
            rtol=1e-7,
            exclude={"counts": counts},
        ),
        Case(
            name="CauseSpecificPanelCountRegression",
            fitters=("surpyval.recurrent.CauseSpecificPanelCountRegression",),
            model_class="surpyval.recurrent.CauseSpecificPanelCountRegression",
            interface=COUNTING_REGRESSION,
            data=functools.partial(panel_causes_data, True),
            fit=_fit(rc.CauseSpecificPanelCountRegression),
            functions=("total_cif",),
            event_functions=("cif",),
            events=("a", "b"),
            x=X_REC,
            Z=Z_REC,
            z_style="single",
            rows=("x", "Z", "n", "i", "e"),
            covariates="Z",
            drops_missing_covariate=False,
            paths={"fit_from_df": cause_reg_from_df},
            coefficients=lambda m: np.array(
                [m.models[k].params for k in m.event_types]
            ),
            # Each cause's unspecified baseline absorbs a constant.
            intercept=True,
            rtol=1e-6,
            exclude={"counts": counts},
        ),
    ]


# ---------------------------------------------------------------------------
# Relative survival: net survival and excess hazards beyond a rate table
# ---------------------------------------------------------------------------
_RELATIVE_ROWS = ("x", "c", "n", "age", "year", "stratum")
_RATE_TABLE_UNITS = (
    "the rate table's rates are per unit of time and its ages and years "
    "are times too, so a change of unit rescales them all, which the "
    "property does not do; the change of unit is checked in "
    "tests/univariate/test_relative_survival.py"
)


def _relative_df(fitter, regression=False):
    def run(d):
        keys = _RELATIVE_ROWS + (("Z",) if regression else ())
        df, rest = _frame(d, keys)
        names = {f"{k}_col": k for k in _RELATIVE_ROWS if k in df}
        if regression:
            names["Z_cols"] = _column_names(df, "Z")
        return fitter.fit_from_df(df, **names, **rest)

    return run


def _relative():
    return [
        Case(
            name="RelativeSurvival",
            fitters=("surpyval.RelativeSurvival",),
            model_class="surpyval.RelativeSurvival",
            interface=UNIVARIATE,
            data=relative_data,
            fit=_fit(sp.RelativeSurvival),
            functions=("sf", "ff", "Hf"),
            x=X_UNI,
            rows=_RELATIVE_ROWS,
            labels=("age", "year", "stratum"),
            paths={"fit_from_df": _relative_df(sp.RelativeSurvival)},
            rtol=1e-9,
            exclude={
                "units": _RATE_TABLE_UNITS,
                "bounds": "net survival is a difference of hazards, not a "
                "probability: it rises where fewer units fail than the "
                "population rates expect (between the events, as the "
                "expected hazard accrues), and can exceed 1 (documented, "
                "principle 9)",
            },
        ),
        Case(
            name="ExcessHazard",
            fitters=("surpyval.ExcessHazard",),
            model_class="surpyval.ExcessHazard",
            interface=REGRESSION,
            data=relative_reg_data,
            fit=_fit(sp.ExcessHazard),
            functions=UNI_FUNCTIONS,
            x=X_REG,
            Z=Z_REG,
            rows=("x", "Z") + _RELATIVE_ROWS[1:],
            covariates="Z",
            labels=("age", "year", "stratum"),
            paths={"fit_from_df": _relative_df(sp.ExcessHazard, True)},
            coefficients=lambda m: m.coef,
            # The baseline excess hazard absorbs a constant column.
            intercept=True,
            draw=lambda m, s: m.random(15, Z_REG[:2], random_state=s)[0],
            explicit_seed=True,
            exclude={"units": _RATE_TABLE_UNITS},
        ),
    ]


def _discrete_time_multistate():
    """The discrete-time multi-state model: a constant baseline per
    transition, a free one, and a log one on the reset clock with the
    baseline-category logit."""
    cls = ms.DiscreteTimeMultiState

    def from_df(d, **own):
        names = ("x", "e", "state", "tl", "n")
        df = pd.DataFrame({name: d[name] for name in names})
        df["z0"] = d["Z"][:, 0]
        return cls.fit_from_df(
            df,
            "x",
            "z0",
            "e",
            "state",
            tl_col="tl",
            n_col="n",
            transitions=d["transitions"],
            **own,
        )

    def from_data(d, **own):
        data = sp.SurpyvalData(
            d["x"], n=d["n"], tl=d["tl"], e=d["e"], s=d["state"], Z=d["Z"]
        )
        return cls.fit(data, transitions=d["transitions"], **own)

    def starve(d, **own):
        # Only units with the covariate at its highest, 1, move from the
        # first state into the second: that move's coefficient runs to
        # infinity, and the fit refuses.
        a, b = d["transitions"][0]
        gone = (d["Z"][:, 0] < 1) & (d["state"] == a) & (d["e"] == b)
        return cls.fit(**{**d, "e": np.where(gone, None, d["e"])}, **own)

    out = []
    for name, own in (
        ("DiscreteTimeMultiState", {"baseline": "constant"}),
        ("DiscreteTimeMultiState[free]", {}),
        (
            "DiscreteTimeMultiState[logit,log,reset]",
            {"link": "logit", "baseline": "log", "clock": "reset"},
        ),
    ):
        out.append(
            Case(
                name=name,
                fitters=("surpyval.multistate.DiscreteTimeMultiState",),
                model_class="surpyval.multistate.DiscreteTimeMultiState",
                interface=STATES_REGRESSION,
                data=functools.partial(ms_count_data, name.endswith("[free]")),
                fit=_fit(cls, **own),
                functions=(),
                event_functions=("occupancy",),
                events=_MS_STATES,
                x=X_MSR,
                Z=Z_MS,
                rows=("x", "Z", "e", "state", "tl", "n"),
                times=("x", "tl"),
                covariates="Z",
                drops_missing_covariate=False,
                paths={
                    "fit_from_df": functools.partial(from_df, **own),
                    "fit(data)": functools.partial(from_data, **own),
                },
                draw=lambda m, s: m.random(
                    8, [[0.0], [1.0]], 6, 0, random_state=s
                )["x"],
                explicit_seed=True,
                coefficients=lambda m: m.betas,
                intercept=True,
                continuous=False,
                rtol=1e-6,
                starve=functools.partial(starve, **own),
                exclude={
                    "units": "the counts are whole numbers; rescaling "
                    "leaves the lattice (as the discrete distributions)",
                },
            )
        )
    return out


def _discrete_time_causes():
    """The discrete-time competing-risks regression: grouped proportional
    hazards with a free baseline per cause, and the baseline-category
    logit with a constant one."""
    fitter = sp.DiscreteTimeCompetingRisks

    def from_df(d, formula=False, **kwargs):
        df = pd.DataFrame(
            {"x": d["x"], "e": d["e"], "n": d["n"], "z0": d["Z"][:, 0]}
        )
        covariates = {"formula": "z0"} if formula else {"Z_cols": ["z0"]}
        return fitter.fit_from_df(
            df, "x", "e", n_col="n", **covariates, **kwargs
        )

    def starve(d, **kwargs):
        # Cause b has no failure at one covariate level: its coefficient
        # runs to infinity, and the fit refuses.
        gone = (d["Z"][:, 0] == 1.0) & (d["e"] == "b")
        return fitter.fit(**{**d, "e": np.where(gone, None, d["e"])}, **kwargs)

    out = []
    for name, own in (
        ("DiscreteTimeCompetingRisks", {}),
        (
            "DiscreteTimeCompetingRisks[logit,constant]",
            {"link": "logit", "baseline": "constant"},
        ),
    ):
        out.append(
            Case(
                name=name,
                fitters=(
                    () if own else ("surpyval.DiscreteTimeCompetingRisks",)
                ),
                model_class="surpyval.DiscreteTimeCompetingRisksModel",
                interface=CAUSES_REGRESSION,
                data=discrete_cr_data,
                fit=_fit(fitter, **own),
                functions=("sf", "ff", "Hf", "hf", "df"),
                event_functions=("cif",),
                events=("a", "b"),
                x=X_DREG,
                Z=Z_CR,
                rows=("x", "Z", "e", "n"),
                covariates="Z",
                paths={
                    "fit_from_df": functools.partial(from_df, **own),
                    "formula": functools.partial(from_df, formula=True, **own),
                },
                draw=lambda m, s: m.random(15, Z_CR[:2], random_state=s)[0][
                    "x"
                ],
                explicit_seed=True,
                coefficients=lambda m: m.beta,
                intercept=True,
                continuous=False,
                rtol=1e-6,
                starve=functools.partial(starve, **own),
                exclude={
                    "units": "the counts are whole numbers; rescaling "
                    "leaves the lattice (as the discrete distributions)",
                },
            )
        )
    return out


def _causes_frailty():
    """The competing-risks regression with a frailty shared by a group's
    units, on every cause; and with delayed entry, whose likelihood is
    conditional on the groups' survival to it."""
    fitter = sp.CompetingRisksFrailty

    def from_df(d, formula=False):
        df = pd.DataFrame({k: d[k] for k in ("x", "e", "n", "groups")})
        df["z0"] = d["Z"][:, 0]
        tl = {}
        if "tl" in d:
            df["tl"] = d["tl"]
            tl = {"tl_col": "tl"}
        covariates = {"formula": "z0"} if formula else {"Z_cols": ["z0"]}
        return fitter.fit_from_df(
            df, "x", "e", "groups", n_col="n", **covariates, **tl
        )

    plain = Case(
        name="CompetingRisksFrailty",
        fitters=("surpyval.CompetingRisksFrailty",),
        model_class="surpyval.CompetingRisksFrailty",
        interface=CAUSES_REGRESSION,
        data=grouped_cr_data,
        fit=_fit(fitter),
        # (qf(p, Z) is checked in the model's own tests, as
        # ParametricCompetingRisksRegression's)
        functions=("sf", "ff", "Hf", "hf", "df"),
        event_functions=("cif",),
        events=("a", "b"),
        x=X_CR,
        Z=Z_CR,
        rows=("x", "Z", "e", "n", "groups"),
        labels=("groups",),
        covariates="Z",
        paths={
            "fit_from_df": from_df,
            "formula": functools.partial(from_df, formula=True),
        },
        draw=None,
        coefficients=lambda m: m.beta,
        intercept=True,
    )
    return [
        plain,
        replace(
            plain,
            name="CompetingRisksFrailty[entry]",
            fitters=(),
            data=entry_grouped_cr_data,
            rows=(*plain.rows, "tl"),
            times=("x", "tl"),
            paths={"fit_from_df": from_df},
        ),
    ]


def _discrete_time():
    """The discrete-time hazard regression: lives in whole counts with
    covariates, a regression of times (DECISIONS.md, 30 Nov 2026), so in
    the battery, unlike the binomial regression of failures on demand."""

    def starve(d):
        # A covariate level with no failures (every unit with z0 = 1
        # censored): the likelihood has no finite maximum, and the fit
        # refuses.
        c = np.where(d["Z"][:, 0] == 1.0, 1, d["c"])
        return sp.DiscreteTimeRegression.fit(**{**d, "c": c})

    return [
        replace(
            regression(
                "DiscreteTimeRegression",
                sp.DiscreteTimeRegression,
                data=discrete_reg_data,
                x=X_DREG,
                model_class="surpyval.DiscreteTimeRegressionModel",
                coefficients=_beta,
                intercept=True,
                rtol=1e-6,
                exclude={
                    "units": "the counts are whole numbers; rescaling "
                    "leaves the lattice (as the discrete distributions)",
                },
            ),
            continuous=False,
            starve=starve,
        ),
        replace(
            regression(
                "DiscreteTimeRegression[logit,constant]",
                sp.DiscreteTimeRegression,
                data=discrete_reg_data,
                x=X_DREG,
                fitters=(),
                model_class="surpyval.DiscreteTimeRegressionModel",
                fit=_fit(
                    sp.DiscreteTimeRegression,
                    link="logit",
                    baseline="constant",
                ),
                paths={
                    "fit_from_df": lambda d: (
                        sp.DiscreteTimeRegression.fit_from_df(
                            pd.DataFrame(d["Z"], columns=["z0", "z1"]).assign(
                                x=d["x"], c=d["c"], n=d["n"]
                            ),
                            x_col="x",
                            c_col="c",
                            n_col="n",
                            Z_cols=["z0", "z1"],
                            link="logit",
                            baseline="constant",
                        )
                    )
                },
                coefficients=_beta,
                intercept=True,
                rtol=1e-6,
                exclude={
                    "units": "the counts are whole numbers; rescaling "
                    "leaves the lattice (as the discrete distributions)",
                },
            ),
            continuous=False,
            starve=starve,
        ),
    ]


def _discrete_baselines():
    """The regressions on a discrete baseline (#2236): a failure's
    probability in place of its density. The rest of the families refuse
    one (tests/univariate/regression/test_discrete_baseline.py)."""
    return [
        replace(
            regression(
                f"{kind}[DiscreteWeibull]",
                getattr(sp, kind)(sp.DiscreteWeibull),
                data=discrete_reg_data,
                x=X_DREG,
                fitters=(),
                slow=slow,
                exclude={
                    "units": "the counts are whole numbers; rescaling "
                    "leaves the lattice (as the discrete distributions)",
                },
            ),
            continuous=False,
        )
        for kind, slow in (("PH", frozenset()), ("PO", REFIT_PROPERTIES))
    ]


CASES: list[Case] = (
    _univariate()
    + _regression_family()
    + _accelerated_life_family()
    + _frailty_family()
    + _semi_parametric()
    + _trees()
    + _competing_risks()
    + _multistate()
    + _recurrent()
    + _degradation()
    + _copulas()
    + _copula_regressions()
    + _copulas_nd()
    + _dabrowska()
    + _bivariate_turnbull()
    + _vines()
    + _joint()
    + _joint_markers()
    + _spline_regression()
    + _distributional()
    + _mixture_cure()
    + _promotion_time_cure()
    + _equivalence()
    + _service_ageing()
    + _zero_inflated()
    + _landmark()
    + _panel_multistate()
    + _bayes()
    + _bayes_regression()
    + _bayes_recurrent()
    + _bayes_renewals()
    + _bayes_competing_risks()
    + _bayes_multistate()
    + _bayes_panel()
    + _bayes_software()
    + _bayes_degradation()
    + _panel_count()
    + _relative()
    + _discrete_time()
    + _discrete_baselines()
    + _discrete_time_causes()
    + _causes_frailty()
    + _discrete_time_multistate()
)

# Fits whose optimum moves by more than 1e-4 (relative) when the data are
# rescaled or reordered: the optimiser stops at its own tolerance, and a
# flat likelihood turns that into a larger change in the predictions.
_LOOSE: tuple[str, ...] = ("LogNormalAH", "WeibullAL[InverseExponential]")
_LOOSE += ("CauseSpecificNHPP", "GammaProcess")
# LogNormalAFT agrees to 1e-4 with the numpy/scipy of the development
# environment but moved by 2.3e-4 in sf under the newer ones CI installs
# (numpy 2.5, scipy 1.18): the same optimiser-tolerance effect.
_LOOSE += ("LogNormalAFT",)
# LogisticAH: counts against repeated rows agree to 1e-6 here, but CI's
# Python 3.11 runner (the same numpy 2.4 / scipy 1.17) stops 1.7e-4 apart
# in ff at a value near 0 (-0.0194), on every run: the same effect.
_LOOSE += ("LogisticAH",)
CASES = [replace(c, rtol=1e-3) if c.name in _LOOSE else c for c in CASES]


# ---------------------------------------------------------------------------
# fit_from_df paths (#511): every fitter reads a DataFrame, and gives the
# model its fit gives on the same arrays. Each family names the columns as
# its fit_from_df does (utils/dataframe.py).
# ---------------------------------------------------------------------------
def _frame(d, keys):
    """The per-row entries ``keys`` of a fixture as DataFrame columns (a
    2-D entry as columns ``<key>0``, ``<key>1``, ...), and the rest."""
    cols, rest = {}, {}
    for key, value in d.items():
        if key not in keys:
            rest[key] = value
            continue
        value = np.asarray(value)
        if value.ndim == 2:
            for k in range(value.shape[1]):
                cols[f"{key}{k}"] = value[:, k]
        else:
            cols[key] = value
    return pd.DataFrame(cols), rest


def _column_names(df, key):
    return [k for k in df.columns if k[: len(key)] == key and k != key]


def _uni_df(fitter, **fixed):
    """``x_col``, ``c_col``, ``n_col``, ``tl_col`` (and ``xl_col`` /
    ``xr_col`` for interval rows), the univariate fit_from_df's names."""

    def run(d):
        df, rest = _frame(d, ("x", "c", "n", "tl", "tr"))
        if "x" in df:
            names = {"x_col": "x"}
        else:
            df = df.rename(columns={"x0": "xl", "x1": "xr"})
            names = {"xl_col": "xl", "xr_col": "xr"}
        names |= {f"{k}_col": k for k in ("c", "n", "tl", "tr") if k in df}
        return fitter.fit_from_df(df, **names, **fixed, **rest)

    return run


def _col_df(fitter, keys=("x", "i", "c", "n", "e"), **fixed):
    """The ``<key>_col`` names (and ``Z_cols``) of the recurrent,
    regression and competing-risks fit_from_df."""

    def run(d):
        df, rest = _frame(d, keys + ("Z",))
        names = {f"{k}_col": k for k in keys if k in df}
        if "Z" in d:
            names["Z_cols"] = _column_names(df, "Z")
        return fitter.fit_from_df(df, **names, **fixed, **rest)

    return run


def _bayes_col_df(fitter, keys, priors=None, **fixed):
    """The ``<key>_col`` names of a recurrent fitter's fit_bayes_from_df
    (the Bayesian options as the case's ``fit`` passes them)."""

    def run(d):
        df, _ = _frame(d, keys + ("Z",))
        names = {f"{k}_col": k for k in keys if k in df}
        if "Z" in d:
            names["Z_cols"] = _column_names(df, "Z")
        options = dict(fixed)
        if priors is not None:
            options["priors"] = priors(d)
        return fitter.fit_bayes_from_df(df, **names, **options)

    return run


def _copula_df(fitter, **fixed):
    def run(d):
        df, rest = _frame(d, ("x", "n"))
        return fitter.fit_from_df(
            df, x_cols=_column_names(df, "x"), n_col="n", **fixed, **rest
        )

    return run


def _copula_regression_df(name):
    options, follows = _copula_regression_options(name)

    def run(d):
        df, rest = _frame(d, ("x", "n", "load", "group"))
        if follows:
            rest["Z_dependence_cols"] = "load"
        return mv.CopulaRegression.fit_from_df(
            df,
            x_cols=_column_names(df, "x"),
            n_col="n",
            Z_cols=[["load"], ["group"]],
            **options,
            **rest,
        )

    return run


def _df_paths():
    """Case name -> its fit_from_df path, for the cases that had none."""
    paths = {
        name: _uni_df(getattr(sp, name))
        for name in ("KaplanMeier", "NelsonAalen", "FlemingHarrington")
    }
    paths["Turnbull"] = _uni_df(sp.Turnbull)
    paths["Weibull[xcnt]"] = _uni_df(sp.Weibull)
    paths["Weibull[lfp-counts]"] = _uni_df(sp.Weibull, lfp=True)
    paths["RoystonParmar"] = _uni_df(sp.RoystonParmar)
    paths["MixtureModel"] = _uni_df(sp.MixtureModel, dist=sp.Weibull, m=2)
    paths["Binomial"] = _uni_df(sp.Binomial, n_trials=5)
    for name in ("Bernoulli", "FixedEventProbability", "ExactEventTime"):
        paths[name] = _uni_df(getattr(sp, name))
    for kind in ("weibull", "exponential", "non-parametric"):
        paths[f"SurvivalTree[{kind}]"] = _seeded(
            _col_df(ml.SurvivalTree, ("x", "c", "n"), kind=kind)
        )
    for kind in ("non-parametric", "weibull"):
        paths[f"SurvivalTree[causes, {kind}]"] = _seeded(
            _col_df(ml.SurvivalTree, ("x", "e", "n"), kind=kind)
        )
    paths["RandomSurvivalForest[causes]"] = _seeded(
        _col_df(ml.RandomSurvivalForest, ("x", "e", "n"), n_trees=3)
    )
    paths["RandomSurvivalForest"] = _seeded(
        _col_df(ml.RandomSurvivalForest, ("x", "c", "n"), n_trees=3)
    )
    paths["CoxPH[strata]"] = _col_df(
        sp.CoxPH, ("x", "c", "n", "strata"), tie_method="efron"
    )
    paths["CompetingRisks[Kaplan-Meier]"] = _col_df(
        cr.CompetingRisks, ("x", "e", "n"), how="Kaplan-Meier"
    )
    paths["FineGray"] = _col_df(cr.FineGray, ("x", "e", "n"), event="a")
    for label in ("strata", "cluster", "tl"):
        paths[f"FineGray[{label}]"] = _col_df(
            cr.FineGray, ("x", "e", "n", label), event="a"
        )
    for name in _INTENSITIES:
        paths[name] = _col_df(
            _MADE.get(name, lambda name=name: getattr(rc, name))()
        )
    paths["NonParametricCounting"] = _col_df(rc.NonParametricCounting)
    for name in ("ProportionalIntensityHPP", "ProportionalIntensityNHPP"):
        paths[name] = _col_df(getattr(rc, name))
    paths["GeneralizedRenewal"] = _col_df(rc.GeneralizedRenewal)
    paths["ProportionalIntensityRenewal"] = _col_df(
        rc.ProportionalIntensityRenewal
    )
    paths["ProportionalIntensityRenewal[kijima ii]"] = _col_df(
        rc.ProportionalIntensityRenewal, kijima="ii"
    )
    paths["ProportionalIntensityARA"] = _col_df(
        rc.ProportionalIntensityARA, m=1
    )
    paths["ProportionalIntensityARI"] = _col_df(
        rc.ProportionalIntensityARI, m=1
    )
    paths["ProportionalIntensityG1Renewal"] = _col_df(
        rc.ProportionalIntensityG1Renewal
    )
    paths["GeneralizedRenewal[kijima ii]"] = _col_df(
        rc.GeneralizedRenewal, kijima="ii"
    )
    paths["GeneralizedOneRenewal"] = _col_df(rc.GeneralizedOneRenewal)
    paths["ARA"] = _col_df(rc.ARA, m=1)
    paths["ARI"] = _col_df(rc.ARI, m=1)
    paths["CauseSpecificMCF"] = _col_df(rc.CauseSpecificMCF)
    paths["CauseSpecificNHPP"] = _col_df(rc.CauseSpecificNHPP)
    paths["CauseSpecificNHPP[HPP]"] = _col_df(
        rc.CauseSpecificNHPP, dist=rc.HPP
    )
    paths["CrowAMSAA[bayes]"] = _bayes_col_df(
        rc.CrowAMSAA, ("x", "i", "c", "n")
    )
    paths["GeneralizedRenewal[bayes]"] = _bayes_col_df(
        rc.GeneralizedRenewal, ("x", "i", "c", "n")
    )
    paths["GeneralizedOneRenewal[bayes]"] = _bayes_col_df(
        rc.GeneralizedOneRenewal, ("x", "i", "c", "n")
    )
    paths["ARA[bayes]"] = _bayes_col_df(rc.ARA, ("x", "i", "c", "n"), m=2)
    paths["ARI[bayes]"] = _bayes_col_df(rc.ARI, ("x", "i", "c", "n"), m=1)
    paths["HPP[bayes]"] = _bayes_col_df(
        rc.HPP, ("x", "i", "c", "n"), _bayes_hpp_priors
    )
    paths["ProportionalIntensityHPP[bayes]"] = _bayes_col_df(
        rc.ProportionalIntensityHPP, ("x", "i", "c", "n")
    )
    paths["CauseSpecificNHPP[bayes]"] = _bayes_col_df(
        rc.CauseSpecificNHPP, ("x", "i", "c", "n", "e")
    )
    for label, name, kw in (
        ("AndersenGill", "AndersenGill", {}),
        ("PrenticeWilliamsPeterson", "PrenticeWilliamsPeterson", {}),
        (
            "PrenticeWilliamsPeterson[gap]",
            "PrenticeWilliamsPeterson",
            {"time_scale": "gap"},
        ),
        ("WeiLinWeissfeld", "WeiLinWeissfeld", {}),
        ("RecurrentCoxFrailty", "RecurrentCoxFrailty", {}),
        (
            "RecurrentCoxFrailty[lognormal]",
            "RecurrentCoxFrailty",
            {"family": "lognormal"},
        ),
    ):
        paths[label] = _col_df(getattr(rc, name), ("x", "i", "c", "n"), **kw)
    paths["CauseSpecificProportionalIntensity"] = _col_df(
        rc.CauseSpecificProportionalIntensity
    )
    paths["CauseSpecificAndersenGill"] = _col_df(rc.CauseSpecificAndersenGill)
    paths["CauseSpecificFrailty"] = _col_df(rc.CauseSpecificFrailty)
    paths["DestructiveDegradation"] = lambda d: (
        dg.DestructiveDegradation.fit_from_df(
            pd.DataFrame(d), x_col="x", y_col="y", threshold=20.0
        )
    )
    for name in _COPULA_FAMILIES:
        paths[f"{name}Copula"] = _copula_df(
            getattr(mv, name), margins=[sp.Weibull, sp.Weibull]
        )
    for case_name, name, structure in _COPULAS_ND:
        options = {} if structure is None else {"structure": structure}
        paths[case_name] = _copula_df(
            getattr(mv, name), margins=[sp.Weibull] * 3, **options
        )
    for name in ("CopulaRegression", "CopulaRegression[dependence]"):
        paths[name] = _copula_regression_df(name)
    paths["VineCopula[D=3]"] = _copula_df(
        mv.Vine, margins=[sp.Weibull] * 3, **_VINE
    )

    def censored_vine(d):
        df, rest = _frame(d, ("x", "c", "n"))
        return mv.Vine.fit_from_df(
            df,
            x_cols=_column_names(df, "x"),
            c_cols=_column_names(df, "c"),
            n_col="n",
            margins=[sp.Weibull] * 3,
            **_VINE,
            **rest,
        )

    paths["VineCopula[D=3,censored]"] = censored_vine
    for case_name, name, rotation in _ROTATED_COPULAS:
        paths[case_name] = _copula_df(
            getattr(mv, name),
            margins=[sp.Weibull, sp.Weibull],
            rotation=rotation,
        )
    for estimator in ("dabrowska", "prentice-cai", "lin-ying"):
        name = (
            "Dabrowska"
            if estimator == "dabrowska"
            else f"Dabrowska[{estimator}]"
        )
        paths[name] = lambda d, e=estimator: mv.Dabrowska.fit_from_df(
            _frame(d, ("x", "c", "n"))[0],
            x_cols=["x0", "x1"],
            c_cols=["c0", "c1"],
            n_col="n",
            estimator=e,
            common_censoring=e == "lin-ying",
        )
    paths["BivariateTurnbull"] = lambda d: mv.BivariateTurnbull.fit_from_df(
        _frame(d, ("x", "c", "n", "xl", "xr"))[0],
        x_cols=["x0", "x1"],
        c_cols=["c0", "c1"],
        n_col="n",
        xl_cols=["xl0", "xl1"],
        xr_cols=["xr0", "xr1"],
    )
    paths.update(_bayes_cr_ms_df_paths())
    # (its fixture has no counts: the rows alone)
    paths["ClaytonCopula[margins=KaplanMeier]"] = lambda d: (
        mv.Clayton.fit_from_df(
            _frame(d, ("x",))[0],
            x_cols=["x0", "x1"],
            margins=[sp.KaplanMeier, sp.KaplanMeier],
        )
    )
    return paths


def _bayes_cr_ms_df_paths():
    """fit_bayes_from_df of the competing-risks and multi-state fitters,
    with the options each case's fit passes."""

    def pcr(d):
        df = pd.DataFrame({"x": d["x"], "e": d["e"], "n": d["n"]})
        return cr.ParametricCompetingRisks.fit_bayes_from_df(
            df, "x", "e", n_col="n", dist=sp.Exponential
        )

    def pcr_interval(d):
        df = pd.DataFrame(
            {
                "lo": d["x"][:, 0],
                "hi": d["x"][:, 1],
                "c": d["c"],
                "e": d["e"],
                "n": d["n"],
            }
        )
        return cr.ParametricCompetingRisks.fit_bayes_from_df(
            df,
            None,
            "e",
            c_col="c",
            n_col="n",
            xl_col="lo",
            xr_col="hi",
            dist=sp.Exponential,
        )

    def pcrr(d):
        df = pd.DataFrame(
            {"x": d["x"], "e": d["e"], "n": d["n"], "z0": d["Z"][:, 0]}
        )
        return cr.ParametricCompetingRisksRegression.fit_bayes_from_df(
            df, "x", "e", Z_cols=["z0"], n_col="n"
        )

    def spells(d):
        df = pd.DataFrame(
            {
                "x": d["x"],
                "e": d["e"],
                "state": d["state"],
                "tl": d["tl"],
                "n": d["n"],
            }
        )
        if "Z" in d:
            df["z0"] = d["Z"][:, 0]
        return df

    def pms(d):
        return ms.ParametricMultiState.fit_bayes_from_df(
            spells(d),
            "x",
            "e",
            "state",
            tl_col="tl",
            n_col="n",
            transitions=d["transitions"],
            dist=sp.Exponential,
        )

    def pmsr(d):
        return ms.ParametricMultiStateRegression.fit_bayes_from_df(
            spells(d),
            "x",
            ["z0"],
            "e",
            "state",
            tl_col="tl",
            n_col="n",
            transitions=d["transitions"],
            model=sp.ExponentialPH,
        )

    return {
        "ParametricCompetingRisks[bayes]": pcr,
        "ParametricCompetingRisks[interval, bayes]": pcr_interval,
        "ParametricCompetingRisksRegression[bayes]": pcrr,
        "ParametricMultiState[bayes]": pms,
        "ParametricMultiStateRegression[bayes]": pmsr,
    }


def _add_df_path(case, paths=_df_paths()):
    if case.name not in paths:
        return case
    assert "fit_from_df" not in case.paths, case.name
    return replace(case, paths={**case.paths, "fit_from_df": paths[case.name]})


CASES = [_add_df_path(c) for c in CASES]

# Cases with no fit_from_df path, and why (checked by test_fit_paths.py).
NO_DF_PATH: dict[str, str] = {
    "NeverOccurs": "a fixed model, not fitted",
    "InstantlyOccurs": "a fixed model, not fitted",
    "InducedFailureDistribution": "derived from a fitted degradation model",
    # (the subcohort, and the matched sets, are given as arrays)
    "CoxPH[case-cohort]": "fit_case_cohort takes arrays (and Z a DataFrame)",
    "CoxPH[nested case-control]": (
        "fit_nested_case_control takes arrays (and Z a DataFrame)"
    ),
}


# ---------------------------------------------------------------------------
# Options (test_options.py): the uncertainty methods of each case, the
# values its interp= takes and the estimation options of its fit
# ---------------------------------------------------------------------------
_ON_ALL = ("sf", "ff", "Hf", "hf", "df")
_ON_SURVIVAL = ("sf", "ff", "Hf")

# Parametric fits with no covariance to bound with: cb and param_cb
# raise ValueError, as documented ("Only MLE has confidence bounds"; a
# closed-form estimate or a model built from its parameters carries none).
_NO_COVARIANCE = ("ExactEventTime",)
# The probability models: param_cb bounds p from the counts of events and
# trials (exact Clopper-Pearson by default, Wald, likelihood ratio and
# Jeffreys, and the bootstrap of the trials, as options), and
# covariance() is p (1 - p) / N from the same
# counts; cb, quantile_cb and mean_cb raise, pointing to it (#580).
_PROBABILITY_MODELS = ("Binomial", "Bernoulli", "FixedEventProbability")
# The likelihood-ratio search runs pointwise, so it is swept at three
# times, and only in the full suite. Rayleigh, Geometric and Uniform
# joined in #421 (a df bound stalled on the far side of the estimate;
# the Uniform's search stalled at the support's edge), then
# NegativeBinomial and ExpoWeibull (profiles that did not follow their
# valleys, bounds that were rounding noise where they are infinite, and
# bands that were not nested). Beta4's fixture fit has no maximum (#385):
# every bound of it is refused (#1862, _NO_BOUNDS below, and
# test_beta4_no_maximum.py, which also checks an interior fit's
# likelihood-ratio bound against an independent profile).
_LR_X = {
    "Weibull": np.array([4.0, 8.0, 13.0]),
    "Rayleigh": np.array([3.2, 8.0, 14.6]),
    "Geometric": np.array([2.0, 5.0, 8.0]),
    "Uniform": np.array([3.2, 8.0, 14.6]),
    "NegativeBinomial": np.array([2.0, 5.0, 8.0]),
    # One time for ExpoWeibull: its searches in a three-parameter valley
    # take seconds each, and three times tripled a 17-minute sweep. The
    # tail (13) is where its bands were hardest (the hf nesting in #421).
    "ExpoWeibull": np.array([13.0]),
    "PromotionTime(Weibull)": np.array([4.0, 8.0, 13.0]),
}
# The offset, limited-failure and zero-inflated fits' searches run over
# their extra parameters too: the Weibull's in every full run, the other
# families' with the calibration studies. An offset model's times include
# one before its estimated offset (6 on the Weibull's 6.56),
# where the survival is 1 at the estimate but not over the region.
for _family in ("Weibull", "Exponential", "Gamma", "LogNormal"):
    _LR_X[f"{_family}[offset]"] = np.array([6.0, 9.0, 13.0, 18.0])
    _LR_X[f"{_family}[lfp]"] = np.array([4.0, 8.0, 13.0])
    _LR_X[f"{_family}[zi]"] = np.array([4.0, 8.0, 13.0])
_LR_NIGHTLY = {"NegativeBinomial", "ExpoWeibull"} | {
    f"{family}[{variant}]"
    for family in ("Exponential", "Gamma", "LogNormal")
    for variant in ("offset", "lfp", "zi")
}
# The regression models' likelihood-ratio bounds (#583), swept on one
# case of each kind of covariate link, at two times (with the case's
# first two covariate rows): a multiplier on the hazard, on the time, on
# the odds, an additive hazard, and the accelerated life model of #583.
_WHOLE_LINE = ("Normal", "Gumbel", "Logistic")
_REGRESSION_LR_X = {
    "WeibullPH": (2.0, 8.0),
    "LogNormalAFT": (2.0, 8.0),
    "WeibullPO": (2.0, 8.0),
    "WeibullAH": (2.0, 8.0),
    # (an additive hazard's region is found another way with no shape)
    "ExponentialAH": (2.0, 8.0),
    "WeibullAL[PowerExponential]": (3.0, 10.0),
    "WeibullDistributional": (2.0, 8.0),
    "LogNormalDistributional": (2.0, 8.0),
    "WeibullMixtureCure": (2.0, 8.0),
    "WeibullPromotionTimeCure": (2.0, 8.0),
    "WeibullZeroInflated": (2.0, 8.0),
}

# Fits with no parameter covariance by design, so no Wald bounds: the
# Uniform's MLE sits on the sample extremes, where the likelihood's
# curvature says nothing about its uncertainty (#460).
_NO_WALD = {"Uniform"}

# Fits with no bound of any kind: Beta4's fixture fit ran a onto the
# smallest observation, where the likelihood is unbounded, so it has no
# maximum and every bound method refuses, whatever its method= (#1862,
# the maintainer, 19 Dec 2026). test_beta4_no_maximum.py checks each
# refusal and that the alternatives it names give bounds. And a Uniform
# fitted to censored rows, whose estimates alone are known (#2524).
_NO_BOUNDS = {"Beta4", "Uniform[censored]"}


#: The univariate cases whose bootstrap is swept (#286), at
#: these times: the limited-failure and zero-inflated fits of two
#: families. The calls with one ``n_boot`` and seed share one set of
#: refits.
_BOOT_X = {
    f"{family}[{variant}]": np.array([4.0, 8.0, 13.0])
    for family in ("Weibull", "LogNormal")
    for variant in ("lfp", "zi")
}


#: The univariate cases whose bootstrap and BCa bounds are swept on
#: every bound method, at these times: the Beta4 with a maximum, whose
#: fixture's bounds are all refused (#1862). The calls with one
#: ``n_boot`` and seed share one set of refits.
_BOOT_BCA_X = {"Beta4[interior]": np.array([3.1, 3.5, 3.9])}


def _bootstrap_bca_bounds(case):
    out = []
    query = tuple(_BOOT_BCA_X[case.name])
    for how in ("bootstrap", "bca"):
        kw = dict(kwargs={"method": how, **_BOOT}, wald=False, slow=True)
        out += [
            Bound("cb", on=("sf",), query=query, label=f"cb[{how}]", **kw),
            Bound("param_cb", kind="param", label=f"param_cb[{how}]", **kw),
            Bound(
                "quantile_cb",
                point="qf",
                query=(0.1, 0.3),
                label=f"quantile_cb[{how}]",
                **kw,
            ),
            Bound(
                "mean_cb",
                kind="summary",
                query=((),),
                in_range=False,
                label=f"mean_cb[{how}]",
                **kw,
            ),
        ]
    return out


def _bootstrap_bounds(case, on):
    boot = dict(kwargs={"method": "bootstrap", **_BOOT}, wald=False, slow=True)
    return [
        Bound(
            "cb",
            on=on,
            query=tuple(_BOOT_X[case.name]),
            label="cb[bootstrap]",
            **boot,
        ),
        Bound("param_cb", kind="param", label="param_cb[bootstrap]", **boot),
        Bound(
            "quantile_cb",
            point="qf",
            query=(0.1, 0.3),
            label="quantile_cb[bootstrap]",
            **boot,
        ),
    ]


def _pivotal_bounds(case):
    """The pivotal Monte Carlo bounds of a probability-plotting fit, its
    only bounds: on sf, ff and Hf, the quantiles and the parameters. The
    calls with one ``n_sim`` and seed share one simulation."""
    kw = dict(
        kwargs={"method": "pivotal", "n_sim": 999, "random_state": 1},
        wald=False,
    )
    on = tuple(f for f in ("sf", "ff", "Hf") if f in case.functions)
    return (
        Bound("cb", on=on, label="cb[pivotal]", **kw),
        Bound("param_cb", kind="param", label="param_cb[pivotal]", **kw),
        Bound(
            "quantile_cb",
            point="qf",
            query=(0.1, 0.3),
            label="quantile_cb[pivotal]",
            **kw,
        ),
    )


#: The cases with the bound that holds at least its level
#: (``method="guaranteed"``): a plain Weibull without truncation
_GUARANTEED_CASES = {"Weibull", "Weibull[complete]"}


def _guaranteed_bounds(case):
    """The bounds that hold at least their level. Their region is one for
    all parameters at once, so a one-sided bound is an end of the two-sided
    one at the same level, as a simultaneous band's may be."""
    kw = dict(
        kwargs={"method": "guaranteed", "random_state": 1},
        wald=False,
        simultaneous=True,
        rtol=1e-6,
    )
    return [
        Bound("cb", on=("sf", "ff", "Hf"), label="cb[guaranteed]", **kw),
        Bound("param_cb", kind="param", label="param_cb[guaranteed]", **kw),
        Bound(
            "quantile_cb",
            point="qf",
            query=(0.1, 0.5),
            label="quantile_cb[guaranteed]",
            **kw,
        ),
    ]


def _parametric_bounds(case):
    if case.name.endswith("[MPP]"):
        return _pivotal_bounds(case)
    if case.name in _NO_BOUNDS:
        return ()
    on = tuple(f for f in _ON_ALL if f in case.functions)
    out = []
    if case.name not in _NO_WALD:
        out += [
            Bound("cb", on=on, kwargs={"method": "wald"}, label="cb[wald]"),
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "wald"},
                label="param_cb[wald]",
            ),
        ]
        # Bounds on the B-lives and the mean (#494)
        out += [
            Bound(
                "quantile_cb",
                point="qf",
                kwargs={"method": "wald"},
                label="quantile_cb[wald]",
            ),
            Bound(
                "mean_cb",
                kind="summary",
                kwargs={"method": "wald"},
                query=((),),
                # Documented: with support ends among the parameters the
                # Wald bound is on the mean's own scale
                in_range=not case.name.startswith("Beta4"),
                label="mean_cb[wald]",
            ),
            # The mean residual life at the case's query times (#825)
            Bound(
                "mrl_cb",
                point="mrl",
                kwargs={"method": "wald"},
                in_range=not case.name.startswith("Beta4"),
                nan_ok=True,
                label="mrl_cb[wald]",
            ),
        ]
        if case.continuous:
            # The restricted mean to the last query time
            out.append(
                Bound(
                    "rmst_cb",
                    kind="summary",
                    kwargs={"method": "wald"},
                    query=((_rmst_tau(case),),),
                    label="rmst_cb[wald]",
                )
            )
        # The next window's survival, given an age (cs_cb)
        out.append(
            Bound(
                "cs_cb",
                kind="summary",
                kwargs={"method": "wald"},
                query=_window_query(case),
                label="cs_cb[wald]",
            )
        )
    # The likelihood-ratio search is swept on the cases in _LR_X only.
    # The ExpoWeibull's and NegativeBinomial's sweeps (searches in
    # multi-parameter valleys, seconds each) took about ten minutes on
    # four cores, so they run with the calibration studies; the
    # other four sweep in every run, and test_likelihood_ratio_edges.py
    # checks those two families' edges and valleys directly (#421). The
    # offset, limited-failure and zero-inflated fits sweep theirs too.
    if case.name in _EXACT_CASES:
        out += _exact_bounds(case)
    if case.name in _GUARANTEED_CASES:
        out += _guaranteed_bounds(case)
    if case.name in _BOOT_X:
        out += _bootstrap_bounds(case, on)
    if case.name in _BOOT_BCA_X:
        out += _bootstrap_bca_bounds(case)
    if case.name not in _LR_X:
        return tuple(out)
    x = _LR_X[case.name]
    lr = dict(
        wald=False,
        nan_ok=True,
        rtol=1e-3,
        slow=True,
        nightly=case.name in _LR_NIGHTLY,
    )
    out.append(
        Bound(
            "cb",
            on=on,
            kwargs={"method": "lr"},
            query=tuple(x),
            label="cb[lr]",
            **lr,
        )
    )
    out.append(
        Bound(
            "param_cb",
            kind="param",
            kwargs={"method": "lr"},
            label="param_cb[lr]",
            **lr,
        )
    )
    if case.continuous:
        # (a discrete quantile's bound inverts the band on ff at every
        # count up to it: a likelihood-ratio search at each)
        out.append(
            Bound(
                "quantile_cb",
                point="qf",
                kwargs={"method": "lr"},
                query=(0.1, 0.5, 0.9),
                label="quantile_cb[lr]",
                **lr,
            )
        )
        out.append(
            Bound(
                "mean_cb",
                kind="summary",
                kwargs={"method": "lr"},
                query=((),),
                label="mean_cb[lr]",
                **lr,
            )
        )
        if case.name in _LR_NIGHTLY and (
            "[" in case.name or case.name == "ExpoWeibull"
        ):
            # (an offset, LFP or ZI variant's mean residual life is an
            # integral at every point the searches try: 24 minutes for
            # the offset LogNormal's sweep alone; the Weibull's, in
            # closed form, sweeps the same path. The ExpoWeibull's is an
            # integral too, in a three-parameter valley: one two-sided
            # bound at one time took 414 s on four cores, so its sweep,
            # dozens of them, ran for hours on the 17 October 2026
            # release run.)
            return tuple(out)
        out.append(
            Bound(
                "mrl_cb",
                point="mrl",
                kwargs={"method": "lr"},
                query=tuple(x[:2]),
                label="mrl_cb[lr]",
                **lr,
            )
        )
        out.append(
            Bound(
                "rmst_cb",
                kind="summary",
                kwargs={"method": "lr"},
                query=((_rmst_tau(case),),),
                label="rmst_cb[lr]",
                **lr,
            )
        )
        out.append(
            Bound(
                "cs_cb",
                kind="summary",
                kwargs={"method": "lr"},
                query=_window_query(case),
                label="cs_cb[lr]",
                **lr,
            )
        )
    return tuple(out)


#: The univariate cases whose data have an exact interval (#1639).
_EXACT_CASES = {
    "Exponential[complete]",
    "Uniform",
    "LogNormal[complete]",
    "Weibull[complete]",
    "Gumbel[complete]",
}

#: The two-parameter families, whose exact bounds are on the parameters,
#: the quantiles and sf / ff / Hf (and the mean, but a LogNormal's).
_EXACT_TWO = {
    "Uniform": True,
    "LogNormal[complete]": False,
    "Weibull[complete]": False,
    "Gumbel[complete]": False,
}


def _exact_bounds(case):
    """The exact bounds (``method="exact"``) of a one-parameter family
    on complete data: each function at the ends of the parameter's
    chi-square interval. They do not close onto the estimate as alpha_ci
    -> 1 (the chi-square median is not the estimate), and ``df``, not
    monotone in the parameter, has none."""
    exact = {"kwargs": {"method": "exact"}, "wald": False}
    if case.name in (
        "Weibull[complete]",
        "Gumbel[complete]",
    ):
        # Lawless's: a one-dimensional quadrature per bound, 0.1 s
        exact["slow"] = True
    if case.name in _EXACT_TWO:
        on = tuple(f for f in ("sf", "ff", "Hf") if f in case.functions)
        out = [
            Bound("cb", on=on, label="cb[exact]", **exact),
            Bound("param_cb", kind="param", label="param_cb[exact]", **exact),
            Bound(
                "quantile_cb", point="qf", label="quantile_cb[exact]", **exact
            ),
        ]
        if _EXACT_TWO[case.name]:
            out.append(
                Bound(
                    "mean_cb",
                    kind="summary",
                    query=((),),
                    label="mean_cb[exact]",
                    **exact,
                )
            )
        return out
    on = tuple(f for f in ("sf", "ff", "Hf", "hf") if f in case.functions)
    return [
        Bound("cb", on=on, label="cb[exact]", **exact),
        Bound("param_cb", kind="param", label="param_cb[exact]", **exact),
        Bound("quantile_cb", point="qf", label="quantile_cb[exact]", **exact),
        Bound(
            "mean_cb",
            kind="summary",
            query=((),),
            label="mean_cb[exact]",
            **exact,
        ),
        Bound("mrl_cb", point="mrl", label="mrl_cb[exact]", **exact),
        Bound(
            "rmst_cb",
            kind="summary",
            query=((_rmst_tau(case),),),
            label="rmst_cb[exact]",
            **exact,
        ),
        Bound(
            "cs_cb",
            kind="summary",
            query=_window_query(case),
            label="cs_cb[exact]",
            **exact,
        ),
    ]


def _window_query(case, Z=None):
    """The windows ``cs_cb`` is swept at: from the case's first query time
    to its second, and from its second to its last (with the first
    covariate row of a regression case)."""
    x = np.sort(np.asarray(case.x, dtype=float))
    pairs = ((x[1] - x[0], x[0]), (x[-1] - x[1], x[1]))
    if Z is None:
        return pairs
    return tuple((w, g, Z) for w, g in pairs)


def _rmst_tau(case):
    """The horizon of a case's restricted mean: its last query time."""
    return float(np.max(np.asarray(case.x, dtype=float)))


def _nonparametric_bounds(case):
    out = []
    for bound_type in ("log-log", "plain"):
        for interp in ("step", "linear", "cubic"):
            out.append(
                Bound(
                    "cb",
                    on=_ON_SURVIVAL,
                    kwargs={"bound_type": bound_type, "interp": interp},
                    in_range=bound_type == "log-log",
                    nan_ok=True,
                    label=f"cb[{bound_type},{interp}]",
                )
            )
        # A Turnbull estimate of this case's interval- and left-censored
        # rows refuses every band (#1682), so declares none.
        for method in (
            ("hall-wellner", "nair") if case.name != "Turnbull" else ()
        ):
            out.append(
                Bound(
                    "band",
                    # -log of the plain band is not a band of H: refused.
                    on=(
                        _ON_SURVIVAL
                        if bound_type == "log-log"
                        else ("sf", "ff")
                    ),
                    kwargs={"method": method, "bound_type": bound_type},
                    simultaneous=True,
                    # Not a Wald interval: a whole path rarely stays inside
                    # a narrow strip, so the critical value does not go to
                    # 0 as alpha_ci -> 1 (0.27 at 1 - 1e-6, Hall-Wellner
                    # over the whole range), and the band does not close
                    # onto the estimate. (It used to be left out because
                    # the search at alpha_ci -> 1 did not end, #420.)
                    wald=False,
                    in_range=bound_type == "log-log",
                    nan_ok=True,
                    label=f"band[{method},{bound_type}]",
                )
            )
        out.append(
            Bound(
                "quantile_cb",
                point="qf",
                kwargs={"bound_type": bound_type},
                sides=False,
                # Documented: the upper end is NaN where the interval is
                # open to the right.
                nan_ok=True,
                label=f"quantile_cb[{bound_type}]",
            )
        )
    # The other pointwise interval types (R's survfit conf.type and
    # km.ci's Peto and Rothman intervals).
    for bound_type in ("log", "logit", "arcsine", "peto", "rothman"):
        for interp in ("step", "linear", "cubic"):
            out.append(
                Bound(
                    "cb",
                    on=_ON_SURVIVAL,
                    kwargs={"bound_type": bound_type, "interp": interp},
                    in_range=bound_type != "peto",
                    nan_ok=True,
                    label=f"cb[{bound_type},{interp}]",
                )
            )
    # The band's default scale (#390); none for Turnbull (#1682).
    for method in ("hall-wellner", "nair") if case.name != "Turnbull" else ():
        out.append(
            Bound(
                "band",
                on=_ON_SURVIVAL,
                kwargs={"method": method, "bound_type": "arcsine"},
                simultaneous=True,
                wald=False,
                nan_ok=True,
                label=f"band[{method},arcsine]",
            )
        )
    if case.name != "Turnbull":
        # The bootstrap band (Akritas 1986, #1640): the Hall-Wellner band
        # with a bootstrap critical value. Turnbull's refuses, as it has no
        # theory for interval-censored data, naming cb.
        for bound_type, on in (
            ("arcsine", _ON_SURVIVAL),
            ("plain", ("sf", "ff")),
        ):
            out.append(
                Bound(
                    "band",
                    on=on,
                    kwargs={
                        "method": "bootstrap",
                        "bound_type": bound_type,
                        "n_boot": 40,
                        "random_state": 1,
                    },
                    simultaneous=True,
                    symmetric=False,
                    wald=False,
                    in_range=bound_type == "arcsine",
                    nan_ok=True,
                    label=f"band[bootstrap,{bound_type}]",
                )
            )
    # The case bootstrap's percentile bounds (bootstrap_cb's, which is
    # deprecated: D3, #1637).
    for interp in ("step", "linear"):
        out.append(
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={
                    "method": "bootstrap",
                    "interp": interp,
                    "n_boot": 40,
                    "random_state": 1,
                },
                wald=False,
                nan_ok=True,
                # Each resample reruns the Turnbull EM.
                slow=case.name == "Turnbull",
                label=f"cb[bootstrap,{interp}]",
            )
        )
    out.append(Bound("mean_cb", kind="summary", sides=False, query=((),)))
    # Brookmeyer-Crowley: an inversion of the pointwise bounds, a step
    # function of alpha_ci that does not close onto the median; the upper
    # end is NaN where the interval is open to the right.
    out.append(
        Bound(
            "median_cb", kind="summary", query=((),), wald=False, nan_ok=True
        )
    )
    out.append(
        Bound("rmst", kind="summary", sides=False, query=((6.0,), (12.0,)))
    )
    # The case bootstrap's percentile intervals of the summaries (#1637):
    # the quantiles (NaN where the interval is open), the median and the
    # restricted mean to a tau inside every resample's data.
    boot = {"method": "bootstrap", "n_boot": 40, "random_state": 1}
    out += [
        Bound(
            "quantile_cb",
            point="qf",
            kwargs=boot,
            wald=False,
            nan_ok=True,
            slow=case.name == "Turnbull",
            label="quantile_cb[bootstrap]",
        ),
        Bound(
            "median_cb",
            kind="summary",
            query=((),),
            kwargs=boot,
            wald=False,
            nan_ok=True,
            slow=case.name == "Turnbull",
            label="median_cb[bootstrap]",
        ),
        Bound(
            "mean_cb",
            kind="summary",
            sides=False,
            query=((6.0,),),
            kwargs=boot,
            wald=False,
            slow=case.name == "Turnbull",
            label="mean_cb[bootstrap]",
        ),
        Bound(
            "rmst",
            kind="summary",
            sides=False,
            query=((6.0,),),
            kwargs=boot,
            wald=False,
            slow=case.name == "Turnbull",
            label="rmst[bootstrap]",
        ),
    ]
    if case.name != "Turnbull":
        # The empirical-likelihood bounds (#1638). Turnbull's is for
        # current-status data alone, and this fixture is not that: it
        # refuses, naming cb(x, method='bootstrap').
        for interp in ("step", "linear"):
            out.append(
                Bound(
                    "cb",
                    on=_ON_SURVIVAL,
                    kwargs={"method": "lr", "interp": interp},
                    nan_ok=True,
                    label=f"cb[lr,{interp}]",
                )
            )
        out.append(
            Bound(
                "quantile_cb",
                point="qf",
                kwargs={"method": "lr"},
                sides=False,
                nan_ok=True,
                label="quantile_cb[lr]",
            )
        )
        out.append(
            Bound(
                "median_cb",
                kind="summary",
                query=((),),
                kwargs={"method": "lr"},
                wald=False,
                nan_ok=True,
                label="median_cb[lr]",
            )
        )
    if case.name == "KaplanMeier":
        # The empirical likelihood of the (restricted) mean (#1649), the
        # Kaplan-Meier's alone; the others refuse it, naming the Wald.
        out.append(
            Bound(
                "mean_cb",
                kind="summary",
                sides=False,
                query=((),),
                kwargs={"method": "lr"},
                wald=False,
                label="mean_cb[lr]",
            )
        )
        out.append(
            Bound(
                "rmst",
                kind="summary",
                sides=False,
                query=((6.0,), (12.0,)),
                kwargs={"method": "lr"},
                wald=False,
                label="rmst[lr]",
            )
        )
    # The next window's survival, given an age (#1822): the Wald bound on
    # the window's variance terms, refused by Turnbull's (it names the
    # bootstrap), and the case bootstrap of cs.
    if case.name != "Turnbull":
        out.append(
            Bound(
                "cs_cb",
                kind="summary",
                kwargs={"method": "wald"},
                query=_window_query(case),
                nan_ok=True,
                label="cs_cb[wald]",
            )
        )
        # (and the empirical likelihood of the window, #1602)
        out.append(
            Bound(
                "cs_cb",
                kind="summary",
                kwargs={"method": "lr"},
                query=_window_query(case),
                wald=False,
                nan_ok=True,
                label="cs_cb[lr]",
            )
        )
    out.append(
        Bound(
            "cs_cb",
            kind="summary",
            kwargs=boot,
            query=_window_query(case),
            wald=False,
            nan_ok=True,
            slow=case.name == "Turnbull",
            label="cs_cb[bootstrap]",
        )
    )
    return tuple(out)


def _mcf_bounds(per_cause=False):
    return tuple(
        Bound(
            "mcf_cb",
            point="mcf",
            kwargs={"bound_type": bound_type, "interp": interp},
            in_range=bound_type == "log",
            nan_ok=True,
            per_cause=per_cause,
            label=f"mcf_cb[{bound_type},{interp}]",
        )
        for bound_type in ("log", "plain")
        for interp in ("step", "linear")
    ) + tuple(
        # The case bootstrap over the items (#1637)
        Bound(
            "mcf_cb",
            point="mcf",
            kwargs={
                "method": "bootstrap",
                "interp": interp,
                "n_boot": 40,
                "random_state": 1,
            },
            wald=False,
            nan_ok=True,
            per_cause=per_cause,
            label=f"mcf_cb[bootstrap,{interp}]",
        )
        for interp in ("step", "linear")
    )


def _competing_risks_bounds():
    # The cumulative incidence of each cause (#728), and the all-cause and
    # each cause's net sf / ff / Hf (the single-event estimates' bounds).
    out = []
    for bound_type in ("log-log", "plain"):
        common = dict(
            kwargs={"bound_type": bound_type},
            in_range=bound_type == "log-log",
            nan_ok=True,
        )
        out += [
            Bound(
                "cb",
                on=("cif",),
                per_cause=True,
                label=f"cb[cif,{bound_type}]",
                **common,
            ),
            Bound("cb", on=_ON_SURVIVAL, label=f"cb[{bound_type}]", **common),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                per_cause=True,
                label=f"cb[net,{bound_type}]",
                **common,
            ),
        ]
    # Each cause's restricted mean time lost to two horizons, with its
    # normal interval (rmtl +- z se, as rmst's: not kept above 0).
    out.append(
        Bound(
            "rmtl",
            kind="summary",
            sides=False,
            in_range=False,
            query=(("a", 10.0), ("b", 20.0)),
        )
    )
    return tuple(out)


_PARAM_CB = Bound("param_cb", kind="param")
_BOOT = {"n_boot": 20, "random_state": 1}
# The coefficients of a frailty regression, of the proportional odds and of
# the Cox model: the Wald bound, the profile-likelihood interval (#617),
# slow as the regression models' likelihood-ratio bounds are, and the
# bootstrap (#1633): the cluster bootstrap of a frailty model, the case
# bootstrap of the others. BCa is declared in registry_bound_methods.
_COEFFICIENT_BOUNDS = (
    _PARAM_CB,
    Bound(
        "param_cb",
        kind="param",
        kwargs={"method": "lr"},
        label="param_cb[lr]",
        wald=False,
        nan_ok=True,
        rtol=1e-3,
        slow=True,
    ),
    Bound(
        "param_cb",
        kind="param",
        kwargs={"method": "bootstrap", **_BOOT},
        label="param_cb[bootstrap]",
        wald=False,
        nan_ok=True,
        slow=True,
    ),
)


def _likelihood_ratio_of_one(name):
    """:data:`_COEFFICIENT_BOUNDS` with the likelihood ratio swept on the
    parameter ``name`` alone: for a joint fit whose every call profiles
    all the others, at 10 seconds or more, where a faster case of the same
    class sweeps every parameter."""
    wald, _, bootstrap = _COEFFICIENT_BOUNDS
    return (
        wald,
        Bound(
            "param_cb",
            kind="summary",
            query=((name,),),
            kwargs={"method": "lr"},
            label=f"param_cb[lr, {name}]",
            wald=False,
            rtol=1e-3,
            slow=True,
        ),
        bootstrap,
    )


# The case (or cluster) bootstrap of a semi-parametric regression's curves
# and quantiles (#1602), an end the data do not reach open: nan.
_CURVE_BOOTSTRAP = (
    Bound(
        "cb",
        on=_ON_SURVIVAL,
        kwargs=_BOOT,
        wald=False,
        nan_ok=True,
        slow=True,
    ),
    Bound(
        "quantile_cb",
        point="qf",
        kwargs=_BOOT,
        wald=False,
        nan_ok=True,
        slow=True,
    ),
)
# (swept where the bootstrap is the default: a probe's few refits give both
# the same ends)
_CURVE_BCA = Bound(
    "cb",
    on=("sf",),
    kwargs={"method": "bca", **_BOOT},
    wald=False,
    nan_ok=True,
    slow=True,
    label="cb[bca]",
)


# A degradation model's bounds on the quantiles and the mean of the life it
# gives, and a destructive one's on its parameters: the Wald and the
# likelihood-ratio ones (the bootstraps in registry_bound_methods.py).
_LIFE_BOUNDS = tuple(
    Bound(
        method,
        kind=kind,
        point="qf",
        query=() if kind == "function" else ((),),
        kwargs={"method": how},
        label=f"{method}[{how}]",
        wald=how == "wald",
        rtol=1e-8 if how == "wald" else 1e-3,
    )
    for method, kind in (("quantile_cb", "function"), ("mean_cb", "summary"))
    for how in ("wald", "lr")
)
#: The mean residual life at two ages and the restricted mean to 10
#: (``ResidualMeansMixin``), of a model that is no single distribution.
_RESIDUAL_BOUNDS = tuple(
    Bound(
        method,
        kind=kind,
        point=point,
        query=query,
        kwargs={"method": how},
        label=f"{method}[{how}]",
        wald=how == "wald",
        rtol=1e-3,
        slow=how == "lr",
    )
    for how in ("wald", "lr")
    for method, kind, point, query in (
        ("mrl_cb", "function", "mrl", (0.0, 5.0)),
        ("rmst_cb", "summary", "sf", ((10.0,),)),
    )
)
_LIFE_AND_PARAMETER_BOUNDS = _LIFE_BOUNDS + (
    Bound(
        "param_cb",
        kind="param",
        kwargs={"method": "wald"},
        label="param_cb[wald]",
    ),
    Bound(
        "param_cb",
        kind="param",
        kwargs={"method": "lr"},
        wald=False,
        rtol=1e-3,
        label="param_cb[lr]",
    ),
)


def _first_failure_bounds(Z):
    """A parametric competing-risks model's bounds on the time to the first
    failure and on each cause's rate, by the delta method at every point and
    by the likelihood ratio at one (at the first of the rows ``Z``, for a
    regression): the bootstraps are in registry_bound_methods."""
    mean = ((),) if Z is None else ((np.asarray(Z, float)[0],),)
    lr = {"kwargs": {"method": "lr"}, "wald": False, "slow": True}
    return tuple(
        Bound(
            method,
            query=query,
            label=f"{method}[lr]" if how else method,
            # (minutes, for a regression's: the model without covariates
            # sweeps the same search in every run)
            nightly=bool(how) and Z is not None and method == "quantile_cb",
            **options,
            **how,
        )
        for how in ({}, lr)
        for method, query, options in (
            ("quantile_cb", (0.1,) if how else (), {"point": "qf"}),
            ("mean_cb", mean, {"kind": "summary", "rtol": 1e-3}),
            (
                "iif_cb",
                (5.0, 10.0) if how else (),
                {"point": "iif", "per_cause": True},
            ),
        )
    )


def _frailty_curve_bounds(case):
    """A shared-frailty model's bounds on its curves, quantiles and
    within-group dependence: the Wald ones, and the likelihood ratio at
    two times, one quantile (the bootstraps in registry_bound_methods)."""
    lr = {"kwargs": {"method": "lr"}, "wald": False, "rtol": 1e-3}
    windows = _window_query(case, case.Z[0])
    times = tuple(np.quantile(case.x, (0.25, 0.75)).tolist())
    return (
        Bound("cb", on=_ON_ALL),
        Bound("quantile_cb", point="qf"),
        Bound("cs_cb", kind="summary", query=windows),
        Bound("kendall_tau_cb", kind="summary", query=((),)),
        Bound(
            "cb",
            on=("sf", "hf"),
            query=times,
            label="cb[lr]",
            slow=True,
            **lr,
        ),
        Bound(
            "quantile_cb",
            point="qf",
            query=(0.1,),
            label="quantile_cb[lr]",
            slow=True,
            **lr,
        ),
        Bound(
            "cs_cb",
            kind="summary",
            query=windows[:1],
            label="cs_cb[lr]",
            slow=True,
            **lr,
        ),
    )


# A censored quantile regression's case bootstrap: the calls with the same
# n_boot and seed share one set of refits. (Its quantile is nan above the
# last level the refit reaches.)
_QUANTILE_REGRESSION_BOUNDS = (
    Bound("cb", on=_ON_SURVIVAL, kwargs=_BOOT, wald=False, slow=True),
    Bound(
        "quantile_cb",
        point="qf",
        kwargs=_BOOT,
        wald=False,
        nan_ok=True,
        slow=True,
    ),
    Bound(
        "param_cb",
        kind="coef",
        kwargs={**_BOOT, "tau": 0.5},
        wald=False,
        slow=True,
    ),
)


def _parameter_bounds(case):
    """``param_cb(name, Z=row)`` of a distributional regression, at the
    first covariate row, on its second parameter (an Exponential's only
    one): positive in every family, so above 0 as a "summary" is."""
    names = list(_DISTRIBUTIONAL_PARAMETERS[case.name])
    row = np.asarray(case.Z, dtype=float)[:1]
    query = ((names[min(1, len(names) - 1)],),)
    out = [
        Bound(
            "param_cb",
            kind="summary",
            query=query,
            kwargs={"Z": row},
            label="param_cb[Z]",
        )
    ]
    if case.name in _REGRESSION_LR_X:
        out += [
            Bound(
                "param_cb",
                kind="summary",
                query=query,
                kwargs={"Z": row, "method": "lr"},
                label="param_cb[Z, lr]",
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                slow=True,
            ),
            Bound(
                "param_cb",
                kind="summary",
                query=query,
                kwargs={"Z": row, "method": "bootstrap", **_BOOT},
                label="param_cb[Z, bootstrap]",
                wald=False,
                slow=True,
            ),
        ]
    return tuple(out)


#: Each distributional case's distribution's parameters.
_DISTRIBUTIONAL_PARAMETERS = {
    base + "Distributional": getattr(sp, base).parameter_names
    for base in DISTRIBUTIONAL_BASELINES
}
_DISTRIBUTIONAL_PARAMETERS.update(
    {
        base + "MixtureCure": [*getattr(sp, base).parameter_names, "lfp_p"]
        for base in CURE_LATENCIES
    }
)
_DISTRIBUTIONAL_PARAMETERS.update(
    {
        base
        + "PromotionTimeCure": [
            *getattr(sp, base).parameter_names,
            "theta",
        ]
        for base in CURE_LATENCIES
    }
)
_DISTRIBUTIONAL_PARAMETERS.update(
    {
        base + "ZeroInflated": [*getattr(sp, base).parameter_names, "f0"]
        for base in CURE_LATENCIES
    }
)


def _multistate_bounds(variances):
    """The bounds on each state's occupation probability, for each
    variance and bound type (a 'normal' interval can leave [0, 1])."""
    return tuple(
        Bound(
            "cb",
            point="occupancy",
            per_cause=True,
            kwargs=(
                {"bound_type": t}
                if v is None
                else {"variance": v, "bound_type": t}
            ),
            in_range=t == "log-log",
            label=f"cb[{t}]" if v is None else f"cb[{v}, {t}]",
        )
        for v in variances
        for t in ("log-log", "plain")
    )


def _panel_count_bounds(regression):
    # Percentile bootstraps of refits to resampled units. (The normal
    # interval on the coefficients, method='normal', is deprecated in
    # v0.33 and not swept: D3.)
    out = tuple(
        Bound(
            "mcf_cb",
            point="mcf",
            kwargs={"interp": interp, **_BOOT},
            wald=False,
            nan_ok=True,
            label=f"mcf_cb[{interp}]",
        )
        for interp in ("step", "linear")
    )
    if not regression:
        return out
    return out + (
        Bound(
            "param_cb",
            kind="param",
            kwargs=_BOOT,
            wald=False,
            label="param_cb[bootstrap]",
        ),
    )


def _panel_causes_bounds(function):
    # The same bootstrap, of each cause's mean and of the total's, whose
    # refits read one draw of the units.
    return tuple(
        Bound(
            f"{name}_cb",
            point=name,
            kwargs={"interp": interp, **_BOOT},
            wald=False,
            nan_ok=True,
            per_cause=per_cause,
            label=f"{name}_cb[{interp}]",
        )
        for name, per_cause in (
            (function, True),
            (f"total_{function}", False),
        )
        for interp in ("step", "linear")
    )


_LENGTH_OF_STAY = Bound(
    "length_of_stay_cb",
    point="length_of_stay",
    per_cause=True,
    # (inside (0, x - s), not the range of a probability)
    in_range=False,
)


# The fixtures' processes that level off: the three finite-fault growth
# models, and the Cox-Lewis fixture's falling intensity.
_REMAINING_FAULTS = dict.fromkeys(
    ("GoelOkumoto", "YamadaDelayedS", "InflectionS", "CoxLewis")
    + ("RayleighDefects", "EffortClock", "ChangePoint"),
    (Bound("remaining_faults_cb", point="remaining_faults"),),
)

# The likelihood ratio and the case bootstrap over the systems (#1634),
# swept on two representatives: CrowAMSAA (and its bootstrap) and
# GoelOkumoto (with the faults left); the other families declare them in
# registry_bound_methods.py. A search of a function is one per time, so
# at two times.
_PRM_LR = {
    name: tuple(
        Bound(
            method,
            kind="param" if method == "param_cb" else "function",
            point=point,
            query=() if method == "param_cb" else (10.0, 50.0),
            kwargs={"method": "lr"},
            wald=False,
            rtol=1e-6,
            label=f"{method}[lr]",
        )
        for method, point in (
            ("param_cb", "sf"),
            ("cif_cb", "cif"),
            ("iif_cb", "iif"),
            ("mtbf_cb", "mtbf"),
            *(
                (("remaining_faults_cb", "remaining_faults"),)
                if faults
                else ()
            ),
        )
    )
    for name, faults in (("CrowAMSAA", False), ("GoelOkumoto", True))
}
_PRM_BOOTSTRAP = tuple(
    Bound(
        method,
        kind="param" if method == "param_cb" else "function",
        point=point,
        query=() if method == "param_cb" else (10.0, 50.0),
        kwargs={"method": how, **_BOOT},
        wald=False,
        slow=True,
        label=f"{method}[{how}]",
    )
    for method, point in (("param_cb", "sf"), ("cif_cb", "cif"))
    # (the parametric bootstrap, data simulated from the fit: #1730)
    for how in ("bootstrap", "bca", "parametric_bootstrap")
)

# The answers asked of a growth model (#1823): the events expected in a
# stretch and the reliability over a mission, on every process; the time
# to a target intensity or reliability where the fixture's intensity
# falls (every process but the HPP's constant one; upper bounds of inf
# where the data allow a curve that does not come down); the release
# time where it has one (a finite number of faults). The kinds besides
# the default are declared in registry_bound_methods.py, and the
# likelihood ratio swept on GoelOkumoto.
_GROWTH_ANSWERS = (
    Bound("expected_events_cb", kind="summary", query=((60.0, 80.0),)),
    Bound("next_failure_sf_cb", kind="summary", query=((5.0, 60.0),)),
)
_TIME_TO_TARGET = dict.fromkeys(
    ("CrowAMSAA", "Duane", "CoxLewis", "MusaOkumoto")
    + tuple(_REMAINING_FAULTS),
    (
        Bound("time_to_intensity_cb", kind="summary", query=((0.05,),)),
        Bound("time_to_reliability_cb", kind="summary", query=((0.9, 2.0),)),
    ),
)
_RELEASE_TIME = Bound(
    "release_time_cb", kind="summary", query=((5.0, 10.0, 180.0),)
)
# The time to a unit's next failure from the age 60: its median and its
# mean, where the fixture's are finite (the mean is infinite for a
# process with a finite number of failures over all time, and for the
# Cox-Lewis fixture's falling intensity; the median is infinite where
# fewer than log 2 failures are left). Their likelihood ratio is swept
# on CrowAMSAA, an HPP's exact bounds on its own, and the kinds besides
# are declared in registry_bound_methods.py.
_NEXT_QF = Bound("next_failure_qf_cb", kind="summary", query=((0.5, 60.0),))
_NEXT_MEAN = Bound("next_failure_mean_cb", kind="summary", query=((60.0,),))
_NEXT_FAILURE = {
    **dict.fromkeys(
        ("HPP", "CrowAMSAA", "Duane", "MusaOkumoto"), (_NEXT_QF, _NEXT_MEAN)
    ),
    "CoxLewis": (_NEXT_QF,),
}
_NEXT_FAILURE_LR = tuple(
    replace(b, kwargs={"method": "lr"}, wald=False, rtol=1e-6, label=label)
    for b, label in (
        (_NEXT_QF, "next_failure_qf_cb[lr]"),
        (_NEXT_MEAN, "next_failure_mean_cb[lr]"),
    )
)
_NEXT_FAILURE_EXACT = tuple(
    replace(
        b,
        kwargs={"method": "exact"},
        wald=False,
        label=f"{b.method}[exact]",
    )
    for b in (_NEXT_QF, _NEXT_MEAN)
)
_GROWTH_ANSWERS_LR = tuple(
    replace(b, kwargs={"method": "lr"}, wald=False, rtol=1e-6, label=label)
    for b, label in (
        (_GROWTH_ANSWERS[0], "expected_events_cb[lr]"),
        (_GROWTH_ANSWERS[1], "next_failure_sf_cb[lr]"),
        (_RELEASE_TIME, "release_time_cb[lr]"),
        (_TIME_TO_TARGET["GoelOkumoto"][0], "time_to_intensity_cb[lr]"),
        (_TIME_TO_TARGET["GoelOkumoto"][1], "time_to_reliability_cb[lr]"),
    )
)

# Crow's exact bounds on the demonstrated MTBF (and the intensity): at
# the end of the test only, t = 60 for every item of ``recurrent_data``
# (a time-terminated test). They do not close onto the estimate as
# alpha_ci -> 1.
_CROW_EXACT = tuple(
    Bound(
        name,
        point=point,
        kwargs={"method": "exact"},
        query=(60.0,),
        wald=False,
        label=f"{name}[exact]",
    )
    for name, point in (("mtbf_cb", "mtbf"), ("iif_cb", "iif"))
)

# An HPP's exact bounds (Garwood's: ``recurrent_data`` is a
# time-terminated test) on its rate, at every query time. They do not
# close onto the estimate as alpha_ci -> 1.
_HPP_EXACT = (
    *(
        Bound(
            name,
            point=point,
            kwargs={"method": "exact"},
            wald=False,
            label=f"{name}[exact]",
        )
        for name, point in (
            ("cif_cb", "cif"),
            ("iif_cb", "iif"),
            ("mtbf_cb", "mtbf"),
        )
    ),
    Bound(
        "param_cb",
        kind="param",
        kwargs={"method": "exact"},
        wald=False,
        label="param_cb[exact]",
    ),
)


# Jelinski-Moranda: likelihood-ratio sets (of a whole number, for N) and
# the delta method (#1634); one campaign refuses the bootstrap with the
# reason (D2).
_LR_ONLY: dict[str, Any] = {"kwargs": {"method": "lr"}, "wald": False}
# A renewal process's next failure: the chance to run 5, and the median.
_RENEWAL_NEXT = (("next_failure_sf_cb", 5.0), ("next_failure_qf_cb", 0.5))
_JM_WALD: dict[str, Any] = {"kwargs": {"method": "wald"}}
# Littlewood-Verrall: the delta method and the likelihood ratio for each
# parameter (#1634).
_LITTLEWOOD_VERRALL_BOUNDS = (
    Bound("param_cb", kind="param", kwargs={"method": "wald"}, in_range=False),
    Bound("param_cb", kind="param", label="param_cb[lr]", **_LR_ONLY),
    # and on what it predicts of the next failure
    *(
        Bound(
            method,
            kind="summary",
            query=query,
            label=f"{method}[{how}]",
            **(_LR_ONLY if how == "lr" else {"kwargs": {"method": "wald"}}),
        )
        for method, query in (
            ("next_failure_sf_cb", ((5.0,), (60.0,))),
            ("next_failure_qf_cb", ((0.1,), (0.5,))),
            ("current_rate_cb", ((),)),
            ("mtbf_cb", ((),)),
            ("next_failure_mean_cb", ((),)),
        )
        for how in ("lr", "wald")
    ),
)
_JELINSKI_MORANDA_BOUNDS = tuple(
    Bound(
        method,
        kind=kind,
        query=query,
        label=f"{method}[{how}]",
        **(_LR_ONLY if how == "lr" else _JM_WALD),
    )
    for method, kind, query in (
        ("param_cb", "param", ()),
        ("remaining_faults_cb", "summary", ((),)),
        ("current_rate_cb", "summary", ((),)),
        ("mtbf_cb", "summary", ((),)),
        ("next_failure_sf_cb", "summary", ((5.0,), (60.0,))),
        ("next_failure_mean_cb", "summary", ((),)),
    )
    for how in ("lr", "wald")
)


def _copula_bounds(case):
    # The joint sf and the joint CDF are not complements: one sweep
    # each, so that cb_transform does not read one as 1 - the other
    # (#540). The fixture's AMH estimate is on its bound, theta = 1
    # (the data's Kendall's tau is past the family's 1/3), where no
    # Wald bound exists: NaN, with a warning, as documented.
    nan_ok = case.name == "AMHCopula"
    # The case bootstrap (percentiles of refits to resampled units):
    # the calls with one n_boot and seed share one set of refits.
    boot = dict(kwargs={"method": "bootstrap", **_BOOT}, wald=False, slow=True)
    # and the BCa interval of the same refits, its acceleration from the
    # jackknife over the rows
    bca = dict(kwargs={"method": "bca", **_BOOT}, wald=False, slow=True)
    bootstrap = (
        Bound("cb", on=("sf",), label="cb[bootstrap]", **boot),
        Bound("cb", on=("ff",), label="cb[ff, bootstrap]", **boot),
        Bound("param_cb", kind="param", label="param_cb[bootstrap]", **boot),
        Bound("cb", on=("sf",), label="cb[bca]", **bca),
        Bound("param_cb", kind="param", label="param_cb[bca]", **bca),
    )
    # The rank correlations' bounds (the independence copula's are its
    # measures, 0, at every level).
    # A copula of three or more series has a matrix of them, one for
    # each pair, and refuses these bounds, saying to bound a pair's
    # parameter (param_cb) instead.
    measures = (
        ()
        if "[D=" in case.name
        else tuple(
            Bound(m, kind="summary", query=((),), nan_ok=nan_ok)
            for m in ("kendall_tau_cb", "spearman_rho_cb")
        )
    )
    if "margins=KaplanMeier" in case.name:
        # Rank-based margins: the Wald bound on the parameter from the
        # pseudo-likelihood's covariance; a joint probability has the
        # bootstrap only (a step margin has no covariance).
        return (_PARAM_CB,) + measures + bootstrap
    return (
        (
            Bound("cb", on=("sf",), nan_ok=nan_ok),
            Bound("cb", on=("ff",), nan_ok=nan_ok, label="cb[ff]"),
            replace(_PARAM_CB, nan_ok=nan_ok),
        )
        + measures
        + bootstrap
    )


def _copula_regression_bounds(case):
    """The joint sf and ff and each parameter, by every method, and
    Kendall's tau and Spearman's rho (carried through from the
    parameter's)."""
    at = {k: v for k, v in case.call_kwargs.items() if k == "Z_dependence"}
    out = [
        Bound("kendall_tau_cb", kind="summary", query=((),), kwargs=at),
        Bound("spearman_rho_cb", kind="summary", query=((),), kwargs=at),
        Bound("cb", on=("sf",)),
        Bound("cb", on=("ff",), label="cb[ff]"),
        _PARAM_CB,
    ]
    for how in ("lr", "bootstrap", "bca"):
        options: dict[str, Any] = {
            "kwargs": {"method": how, **({} if how == "lr" else _BOOT)},
            "wald": False,
            "slow": True,
        }
        out += [
            Bound("cb", on=("sf",), label=f"cb[{how}]", **options),
            Bound(
                "param_cb", kind="param", label=f"param_cb[{how}]", **options
            ),
        ]
    return tuple(out)


# The case bootstrap of a non-parametric joint survival, on the joint sf
# and CDF and on Kendall's tau from the estimate
_BIVARIATE_NP_BOOT = (
    Bound(
        "cb",
        on=("sf",),
        label="cb[bootstrap]",
        kwargs={"method": "bootstrap", **_BOOT},
        wald=False,
    ),
    Bound(
        "cb",
        on=("ff",),
        label="cb[ff, bootstrap]",
        kwargs={"method": "bootstrap", **_BOOT},
        wald=False,
    ),
    Bound(
        "kendall_tau_cb",
        kind="summary",
        query=((),),
        kwargs=_BOOT,
        wald=False,
    ),
)


# The percentile interval of an occupation probability over refits to
# resamples of the units.
_MULTISTATE_BOOTSTRAP = Bound(
    "cb",
    point="occupancy",
    per_cause=True,
    kwargs={**_BOOT, "method": "bootstrap"},
    wald=False,
    label="cb[bootstrap]",
)


def _cox_frailty_bounds(cls):
    """The bounds of a Cox frailty or mixed-effects model."""
    # (CoxMixedEffectsModel's variance_cb, a table, is not swept: see
    # test_options.NOT_SWEPT.) The cluster bootstrap (#1633); the
    # coefficients' profile likelihood, the fit with one held as an offset
    # (#1726).
    out = [
        _PARAM_CB,
        Bound(
            "param_cb",
            kind="param",
            kwargs={"method": "bootstrap", **_BOOT},
            label="param_cb[bootstrap]",
            wald=False,
            nan_ok=True,
            slow=True,
        ),
        Bound(
            "param_cb",
            kind="param",
            kwargs={"method": "lr"},
            label="param_cb[lr]",
            wald=False,
            nan_ok=True,
            rtol=1e-3,
            slow=True,
        ),
    ]
    if cls == "CoxFrailtyModel":
        out.append(
            Bound(
                "param_cb",
                kind="summary",
                kwargs={"method": "lr"},
                query=(("theta",),),
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                label="param_cb[lr, theta]",
                slow=True,
            )
        )
        out.append(Bound("kendall_tau_cb", kind="summary", query=((),)))
    return tuple(out) + _CURVE_BOOTSTRAP


# The additive hazards cases on a baseline on the whole line, whose mean
# takes off the area under F before 0: their bootstrap bound on the mean
# is swept (it was nan, reading each refit's mean from 0).
_WHOLE_LINE_AH = tuple(f"{name}AH" for name in _WHOLE_LINE)


def _whole_line_ah_mean(case):
    """The bootstrap of the mean of a case of ``_WHOLE_LINE_AH``, which
    reads each refit's mean as mean() does on the whole line (BCa is
    declared in registry_bound_methods.py); none for another case."""
    if case.name not in _WHOLE_LINE_AH:
        return ()
    return (
        Bound(
            "mean_cb",
            kind="summary",
            query=((np.asarray(case.Z, float)[:1],),),
            label="mean_cb[bootstrap]",
            kwargs={"method": "bootstrap", **_BOOT},
            wald=False,
            slow=True,
        ),
    )


#: The Prentice-Cai and Lin-Ying estimates: the bootstrap (their default) and
#: the Wald bound from their influence functions.
_BIVARIATE_NP_WALD_BOOT = (
    Bound("cb", on=("sf",), kwargs={"method": "wald"}),
    Bound("cb", on=("ff",), kwargs={"method": "wald"}, label="cb[ff]"),
) + _BIVARIATE_NP_BOOT


def _bounds(case):
    """The uncertainty methods of ``case``'s model (see :class:`Bound`)."""
    cls = case.model_class.rsplit(".", 1)[-1]
    # Models whose bounds are a fixed set, whatever the case
    fixed = {
        "BayesianParametric": _BAYES_BOUNDS,
        # CoxPH's NPMLE on right-truncated exact times with no covariate:
        # the Wald bound (Keiding and Gill 1990, #1650) on each curve, and
        # the case bootstrap.
        "CoxPH[right-truncated]": (
            # (no coefficient to bound: param_cb has nothing to sweep)
            _PARAM_CB,
            # (the bootstrap, the default, first: a probe of method=None
            # takes the first spec's n_boot and seed)
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs=_BOOT,
                label="cb[bootstrap]",
                wald=False,
                slow=True,
            ),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"method": "wald"},
                label="cb[wald]",
            ),
        ),
        "ProportionalOddsModel": _COEFFICIENT_BOUNDS
        + _CURVE_BOOTSTRAP
        + (_CURVE_BCA,),
        # The sandwich (Wald) bound and the case bootstrap, on the
        # coefficients.
        "RankAFTModel": (
            Bound("param_cb", kind="coef"),
            Bound(
                "param_cb",
                kind="coef",
                kwargs={**_BOOT, "method": "bootstrap"},
                label="param_cb[bootstrap]",
                wald=False,
            ),
        )
        + _CURVE_BOOTSTRAP
        + (_CURVE_BCA,),
        # Lin and Ying's variance of the curve, on each scale (none where
        # its estimated hazard is still 0: nan), and of the coefficients.
        "AdditiveHazardsModel": tuple(
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"bound_type": scale},
                label=f"cb[{scale}]",
                nan_ok=True,
            )
            for scale in ("log-log", "log", "plain")
        )
        + (
            Bound("quantile_cb", point="qf", wald=False, nan_ok=True),
            _PARAM_CB,
        ),
        # The bootstrap of every cause together, and each cause's
        # coefficients; a Fine-Gray model's are each cause's own.
        "CompetingRisksProportionalHazards[Cox]": (
            Bound(
                "cb",
                on=("cif",),
                per_cause=True,
                kwargs=_BOOT,
                wald=False,
                label="cb[cif]",
            ),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs=_BOOT,
                wald=False,
                label="cb[all-cause]",
            ),
            _CURVE_BCA,
            _PARAM_CB,
        ),
        "CompetingRisksProportionalHazards[Fine-Gray]": (
            Bound(
                "cb",
                on=("cif", "sf"),
                per_cause=True,
                kwargs=_BOOT,
                wald=False,
                label="cb[bootstrap]",
            ),
            Bound(
                "cb",
                on=("cif", "sf"),
                per_cause=True,
                kwargs={"method": "wald"},
                label="cb[wald]",
            ),
            _PARAM_CB,
        ),
        # The influence-function (Wald) bound and the case bootstrap, on
        # the joint survival and the joint distribution function.
        # (one sweep each for the joint sf and CDF, which are not
        # complements, as for the copulas)
        "BivariateNonParametric": (
            Bound("cb", on=("sf",)),
            Bound("cb", on=("ff",), label="cb[ff]"),
        )
        + _BIVARIATE_NP_BOOT,
        # The case bootstrap alone (no standard error, and no critical
        # value for a likelihood ratio)
        "BivariateTurnbullModel": _BIVARIATE_NP_BOOT[:2],
        "Dabrowska[prentice-cai]": _BIVARIATE_NP_WALD_BOOT,
        "Dabrowska[lin-ying]": _BIVARIATE_NP_WALD_BOOT,
        "BayesianRegression": _BAYES_REGRESSION_BOUNDS,
        "BayesianCox": _BAYES_COX_BOUNDS,
        "BayesianMixtureCure": _BAYES_REGRESSION_BOUNDS,
        "BayesianZeroInflated": _BAYES_REGRESSION_BOUNDS,
        "BayesianRoystonParmar": _BAYES_REGRESSION_BOUNDS,
        "BayesianFrailty": _BAYES_REGRESSION_BOUNDS,
        "BayesianRecurrence": _BAYES_RECURRENCE_BOUNDS,
        "BayesianRenewal": _BAYES_RENEWAL_BOUNDS,
        "BayesianProportionalIntensity": _BAYES_PI_BOUNDS,
        "BayesianCauseSpecific": _BAYES_CAUSES_BOUNDS,
        "BayesianCompetingRisks": _BAYES_CR_BOUNDS,
        "BayesianCompetingRisksRegression": _BAYES_CRR_BOUNDS,
        "BayesianMultiState": _BAYES_MS_BOUNDS,
        "BayesianMultiStateRegression": _BAYES_MSR_BOUNDS,
        "BayesianPanelMultiState": _BAYES_PANEL_BOUNDS,
        "BayesianPanelMultiStateRegression": _BAYES_PANEL_REG_BOUNDS,
        "BayesianJelinskiMoranda": _BAYES_JM_BOUNDS,
        "BayesianDegradation": _BAYES_PATHS_BOUNDS,
        "BayesianLittlewoodVerrall": _BAYES_LV_BOUNDS,
        "JelinskiMorandaModel": _JELINSKI_MORANDA_BOUNDS,
        "LittlewoodVerrallModel": _LITTLEWOOD_VERRALL_BOUNDS,
        "PanelCountMCF": _panel_count_bounds(False),
        "PanelCountRegression": _panel_count_bounds(True),
        "CauseSpecificPanelCountMCF": _panel_causes_bounds("mcf"),
        "CauseSpecificPanelCountRegression": _panel_causes_bounds("cif"),
        "QuantileRegressionModel": _QUANTILE_REGRESSION_BOUNDS,
        # The Greenwood-type, Aalen-type (mstate) and jackknife (survfit)
        # variances; the Cox model's include its coefficients'.
        "MultiState": _multistate_bounds(("greenwood", "aalen", "robust")),
        "MultiStateProportionalHazards": _multistate_bounds(
            ("aalen", "greenwood")
        )
        + (_MULTISTATE_BOOTSTRAP,),
        # On the reset clock the probabilities are sums with no
        # closed-form variance: the bootstrap alone (Wald is refused).
        "MultiStateProportionalHazards[reset]": (_MULTISTATE_BOOTSTRAP,),
        # The delta method over every transition's parameters, on the
        # occupation probabilities and on the expected length of stay
        # (logit of the fraction of the time, inside (0, x - s)); and each
        # transition's parameters (#1602).
        "ParametricMultiState": _multistate_bounds((None,))
        + (_LENGTH_OF_STAY,)
        + _COEFFICIENT_BOUNDS,
        "ParametricMultiStateRegression": _multistate_bounds((None,))
        + (_LENGTH_OF_STAY,)
        + _COEFFICIENT_BOUNDS,
        "ParametricMultiState[truncated]": _multistate_bounds((None,))
        + (_LENGTH_OF_STAY,)
        + _likelihood_ratio_of_one("ill -> dead: failure_rate"),
        "ParametricMultiStateRegression[interval]": _multistate_bounds((None,))
        + (_LENGTH_OF_STAY,)
        + _likelihood_ratio_of_one("healthy -> ill: failure_rate"),
        # The delta method over the intensities (and coefficients), Wald
        # bounds on each parameter, and on each transient state's mean
        # stay.
        "ParametricPanelMultiState": _multistate_bounds((None,))
        + (_LENGTH_OF_STAY, _PARAM_CB),
        "ParametricPanelMultiStateRegression": _multistate_bounds((None,))
        + (_LENGTH_OF_STAY, _PARAM_CB),
        "PanelMultiState": _multistate_bounds((None,))
        + (
            _PARAM_CB,
            Bound(
                "sojourn_cb",
                kind="summary",
                query=(("healthy",), ("ill",)),
            ),
        ),
        "PanelMultiStateRegression": _multistate_bounds((None,))
        + (
            _PARAM_CB,
            Bound(
                "sojourn_cb",
                kind="summary",
                query=(("healthy", [0.5]), ("ill", [1.0])),
            ),
        ),
        # CompetingRisks fitted to interval-censored rows (the NPMLE
        # route, by case name): the case bootstrap (percentiles), on each
        # cause's cumulative incidence and on the all-cause sf / ff.
        "CompetingRisks[interval]": (
            Bound(
                "cb",
                on=("cif",),
                per_cause=True,
                label="cb[cif]",
                kwargs={"n_boot": 40, "random_state": 0},
                wald=False,
            ),
            Bound(
                "cb",
                on=("sf", "ff"),
                label="cb[all-cause]",
                kwargs={"n_boot": 40, "random_state": 0},
                wald=False,
            ),
        ),
        # Fine-Gray's cumulative incidence: the case bootstrap
        # (percentiles), and on the FineGray cases below the delta
        # method on log Lambda(t | Z); the likelihood-ratio bound
        # refuses, saying why.
        "FineGrayModel": (
            Bound(
                "cb",
                on=("cif", "sf"),
                kwargs={"n_boot": 40, "random_state": 0},
                wald=False,
            ),
            _PARAM_CB,
        ),
        "FineGray": (
            Bound(
                "cb",
                on=("cif", "sf"),
                kwargs={"n_boot": 40, "random_state": 0},
                wald=False,
            ),
            _PARAM_CB,
            Bound(
                "cb",
                on=("cif", "sf"),
                kwargs={"method": "wald"},
                label="cb[wald]",
            ),
        ),
        # ... stratified and clustered, the same two (Zhou et al. 2011,
        # 2012) ...
        **{
            name: (
                Bound(
                    "cb",
                    on=("cif", "sf"),
                    kwargs={"n_boot": 40, "random_state": 0},
                    wald=False,
                ),
                _PARAM_CB,
                Bound(
                    "cb",
                    on=("cif", "sf"),
                    kwargs={"method": "wald"},
                    label="cb[wald]",
                ),
            )
            for name in ("FineGray[strata]", "FineGray[cluster]")
        },
        # ... and with delayed entry, the same two (the Wald bound with
        # the term for the estimated entry distribution).
        "FineGray[tl]": (
            Bound(
                "cb",
                on=("cif", "sf"),
                kwargs={"n_boot": 40, "random_state": 0},
                wald=False,
            ),
            _PARAM_CB,
            Bound(
                "cb",
                on=("cif", "sf"),
                kwargs={"method": "wald"},
                label="cb[wald]",
            ),
        ),
        # Wald, the profile likelihood ratio and the case bootstrap on the
        # linear predictor (#1633); BCa is declared in
        # registry_bound_methods.
        "RoystonParmarModel": (
            Bound("cb", on=_ON_SURVIVAL),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"method": "lr"},
                wald=False,
                rtol=1e-3,
                slow=True,
                label="cb[lr]",
            ),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"method": "bootstrap", **_BOOT},
                wald=False,
                slow=True,
                label="cb[bootstrap]",
            ),
            *_LIFE_BOUNDS,
            *_RESIDUAL_BOUNDS,
            _PARAM_CB,
            Bound("param_cb", kind="param", label="param_cb[lr]", **_LR_ONLY),
        ),
        # Net survival's pointwise bounds on each scale; neither is cut at
        # 1 (net survival can exceed it), nor the "plain" one at 0, where
        # its bound on Hf, -log of it, is NaN (documented).
        "RelativeSurvival": tuple(
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"bound_type": bound_type},
                in_range=False,
                nan_ok=bound_type == "plain",
                label=f"cb[{bound_type}]",
            )
            for bound_type in ("log", "plain")
        ),
        # The delta method on log H, and Wald bounds on each parameter
        # (a baseline rate's on the log scale).
        # Wald, the profile likelihood ratio and the case bootstrap
        # (#1633); BCa is declared in registry_bound_methods.
        "ExcessHazard": (
            Bound("cb", on=_ON_SURVIVAL),
            _PARAM_CB,
            *(
                bound
                for how, extra in (
                    ("lr", {"rtol": 1e-3}),
                    ("bootstrap", {"kwargs": _BOOT}),
                )
                for bound in (
                    Bound(
                        "cb",
                        on=_ON_SURVIVAL,
                        kwargs={"method": how, **extra.get("kwargs", {})},
                        rtol=extra.get("rtol", 1e-8),
                        wald=False,
                        slow=True,
                        label=f"cb[{how}]",
                    ),
                    Bound(
                        "param_cb",
                        kind="param",
                        kwargs={"method": how, **extra.get("kwargs", {})},
                        rtol=extra.get("rtol", 1e-8),
                        wald=False,
                        slow=True,
                        label=f"param_cb[{how}]",
                    ),
                )
            ),
        ),
        # Robust (clustered) Wald bounds on the dynamic prediction from
        # the landmark s, on each of its scales.
        "LandmarkCox": tuple(
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"s": LANDMARK_S, "bound_type": t},
                in_range=t != "plain",
                label=f"cb[{t}]",
            )
            for t in ("log-log", "log", "plain")
        ),
        # The delta method on each function, Wald bounds on the
        # parameters and the profile-likelihood interval. On this fixture
        # the profile of alpha is flat (its deviance level at 2.96 either
        # way), so its interval is open at both ends at 95% and 99%; until
        # 0.28 the search reported finite ends far out (-1.6e31, 9.3e6)
        # after minutes (DECISIONS.md, 13 Nov 2026).
        "SharedFrailtyModel": (
            Bound("cif_cb", point="cif"),
            Bound("iif_cb", point="iif"),
            Bound("mcf_cb", point="mcf"),
            # The likelihood ratio (#1634)
            Bound(
                "cif_cb",
                point="cif",
                label="cif_cb[lr]",
                rtol=1e-6,
                **_LR_ONLY,
            ),
            _PARAM_CB,
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "lr"},
                label="param_cb[lr]",
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                slow=True,
            ),
        ),
        # As the shared frailty's
        "NestedFrailtyModel": (
            Bound("cif_cb", point="cif"),
            Bound("iif_cb", point="iif"),
            Bound("mcf_cb", point="mcf"),
            # The likelihood ratio (#1634)
            Bound(
                "cif_cb",
                point="cif",
                label="cif_cb[lr]",
                rtol=1e-6,
                **_LR_ONLY,
            ),
            _PARAM_CB,
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "lr"},
                label="param_cb[lr]",
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                slow=True,
            ),
        ),
        "JointFrailtyModel": (
            Bound("cif_cb", point="cif"),
            Bound("iif_cb", point="iif"),
            Bound("mcf_cb", point="mcf"),
            Bound("sf_cb", point="sf"),
            # The likelihood ratio (#1634)
            Bound(
                "sf_cb",
                point="sf",
                label="sf_cb[lr]",
                rtol=1e-6,
                slow=True,
                **_LR_ONLY,
            ),
            _PARAM_CB,
            # Weekly only (nightly: the calibration mark; the plan's
            # WEEKLY_ONLY, the maintainer's decision of 16 Dec 2026): its
            # 72 bound calls take over 40 minutes on a runner since the
            # search makes full profile solves (#1837).
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "lr"},
                label="param_cb[lr]",
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                slow=True,
                nightly=True,
            ),
        ),
        # Wald bounds over every parameter, k included; the profile
        # likelihood bound is on k alone; and the life along a usage path
        # (hours at a constant number of starts per hour).
        "EquivalenceModel": (
            Bound("cb", on=_ON_SURVIVAL),
            Bound("param_cb", kind="param", label="param_cb[wald]"),
            Bound(
                "param_cb",
                kind="summary",
                kwargs={"method": "lr"},
                query=(("k",),),
                wald=False,
                rtol=1e-6,
                label="param_cb[lr, k]",
            ),
            Bound(
                "cb_at_usage",
                kind="summary",
                query=((4.0, 0.0), (4.0, 0.3), (8.0, 1.0)),
                label="cb_at_usage",
            ),
            Bound(
                "quantile_cb_at_usage",
                kind="summary",
                query=((0.1, 0.0), (0.5, 0.3), (0.9, 1.0)),
                label="quantile_cb_at_usage",
            ),
            Bound(
                "mean_cb_at_usage",
                kind="summary",
                query=((0.0,), (0.3,)),
                label="mean_cb_at_usage",
            ),
            Bound(
                "mean_cb_at_usage",
                kind="summary",
                query=((0.3,),),
                kwargs={"method": "lr"},
                wald=False,
                rtol=1e-3,
                slow=True,
                label="mean_cb_at_usage[lr]",
            ),
            # The profile likelihood ratio and the case bootstrap over
            # every parameter, k included (#1633); BCa is declared in
            # registry_bound_methods.
            *(
                bound
                for how, extra in (
                    ("lr", {"rtol": 1e-3}),
                    ("bootstrap", {"kwargs": _BOOT}),
                )
                for bound in (
                    Bound(
                        "param_cb",
                        kind="param",
                        kwargs={"method": how, **extra.get("kwargs", {})},
                        rtol=extra.get("rtol", 1e-8),
                        wald=False,
                        slow=True,
                        label=f"param_cb[{how}]",
                    ),
                    Bound(
                        "cb",
                        on=_ON_SURVIVAL,
                        query=(4.0, 8.0),
                        kwargs={"method": how, **extra.get("kwargs", {})},
                        rtol=extra.get("rtol", 1e-8),
                        wald=False,
                        slow=True,
                        label=f"cb[{how}]",
                    ),
                    Bound(
                        "cb_at_usage",
                        kind="summary",
                        query=((4.0, 0.3), (8.0, 1.0)),
                        kwargs={"method": how, **extra.get("kwargs", {})},
                        rtol=extra.get("rtol", 1e-8),
                        wald=False,
                        slow=True,
                        label=f"cb_at_usage[{how}]",
                    ),
                    Bound(
                        "quantile_cb_at_usage",
                        kind="summary",
                        query=((0.1, 0.0), (0.5, 0.3)),
                        kwargs={"method": how, **extra.get("kwargs", {})},
                        rtol=extra.get("rtol", 1e-8),
                        wald=False,
                        slow=True,
                        label=f"quantile_cb_at_usage[{how}]",
                    ),
                )
            ),
        ),
        # Every method on every parameter, the survival at an effective age
        # and at an age under a planned interval, the life there, the
        # ratio of two lives and the rate of ageing (BCa is declared in
        # registry_bound_methods).
        "ServiceAgeingModel": tuple(
            bound
            for how, extra in (
                (None, {}),
                ("lr", {"rtol": 1e-3}),
                ("bootstrap", {"kwargs": _BOOT}),
            )
            for bound in _service_bounds(how, extra)
        ),
        # Wald from the profile likelihood's curvature, the profile
        # likelihood-ratio interval and the case bootstrap; the curves by
        # the case bootstrap alone (cb refuses Wald and LR, #1825).
        "IntervalCoxPHModel": (
            _PARAM_CB,
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "lr"},
                label="param_cb[lr]",
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                slow=True,
            ),
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "bootstrap", **_BOOT},
                label="param_cb[bootstrap]",
                wald=False,
                slow=True,
            ),
            # the curves: the case bootstrap, the one kind (#1825)
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs=_BOOT,
                label="cb[bootstrap]",
                wald=False,
                slow=True,
            ),
        ),
        # CoxPH's full-likelihood route: the coefficients as
        # IntervalCoxPH's, and the curves by the case bootstrap.
        "CoxNPMLEModel": (
            _PARAM_CB,
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "lr"},
                label="param_cb[lr]",
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                slow=True,
            ),
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "bootstrap", **_BOOT},
                label="param_cb[bootstrap]",
                wald=False,
                slow=True,
            ),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs=_BOOT,
                label="cb[bootstrap]",
                wald=False,
                slow=True,
            ),
        )
        + (
            (
                Bound(
                    "cb",
                    on=("cif",),
                    per_cause=True,
                    kwargs=_BOOT,
                    label="cb[cif, bootstrap]",
                    wald=False,
                    slow=True,
                ),
            )
            if case.events
            else ()
        ),
        "AalenAdditiveModel": (Bound("cb", on=_ON_SURVIVAL),),
        # The delta-method Wald bounds on the curves, on each scale, and
        # on the multiplicative coefficients.
        "CoxAalenModel": tuple(
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"bound_type": scale},
                label=f"cb[{scale}]",
            )
            for scale in ("log-log", "log", "plain")
        )
        + (
            # (an end past the data is open: nan)
            Bound("quantile_cb", point="qf", wald=False, nan_ok=True),
            Bound("param_cb", kind="coef"),
        ),
        # A Cox fit to a sampled cohort: Wald alone, from the design's
        # variance, on the curves, the quantiles and the coefficients.
        **dict.fromkeys(
            ("CaseCohortModel", "NestedCaseControlModel"),
            tuple(
                Bound(
                    "cb",
                    on=_ON_SURVIVAL,
                    kwargs={"bound_type": bound_type},
                    label=f"cb[{bound_type}]",
                )
                for bound_type in ("log", "log-log", "plain")
            )
            + (
                Bound("quantile_cb", point="qf", wald=False, nan_ok=True),
                _PARAM_CB,
            ),
        ),
        # The delta method on the mean, and on the parameters with the
        # profile-likelihood interval
        "RecurrentCoxFrailtyModel": (
            Bound("cif_cb", point="cif"),
            _PARAM_CB,
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "lr"},
                label="param_cb[lr]",
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                slow=True,
            ),
        ),
        # The sandwich (Wald) bounds on the coefficients and the mean, and
        # the bootstrap over the units
        "GhoshLinModel": (
            Bound("mcf_cb", point="mcf"),
            _PARAM_CB,
            Bound(
                "mcf_cb",
                point="mcf",
                kwargs={**_BOOT, "method": "bootstrap"},
                label="mcf_cb[bootstrap]",
                wald=False,
                nan_ok=True,
                slow=True,
            ),
            Bound(
                "param_cb",
                kind="param",
                kwargs={**_BOOT, "method": "bootstrap"},
                label="param_cb[bootstrap]",
                wald=False,
            ),
        ),
        # The Cox model's predicted curves (R's survfit conf.types), their
        # quantiles by inverting those (an end past the data is open: nan)
        # and by the refits' own, and the coefficients.
        "SemiParametricRegressionModel": tuple(
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"bound_type": bound_type},
                label=f"cb[{bound_type}]",
            )
            for bound_type in ("log", "log-log", "plain")
        )
        + (
            Bound("quantile_cb", point="qf", wald=False, nan_ok=True),
            Bound(
                "quantile_cb",
                point="qf",
                kwargs={"method": "bootstrap", **_BOOT},
                label="quantile_cb[bootstrap]",
                wald=False,
                nan_ok=True,
                slow=True,
            ),
        )
        + _COEFFICIENT_BOUNDS,
        # The robust (items as clusters) bounds on the scaled cumulative
        # baseline, on its log scale and plain.
        "RecurrentCoxModel": tuple(
            Bound(
                "cif_cb",
                point="cif",
                kwargs={"bound_type": bound_type},
                label=f"cif_cb[{bound_type}]",
            )
            for bound_type in ("log", "plain")
        )
        + (_PARAM_CB,),
        # Each cause's own model's bounds, and the totals over the causes
        # (the causes' delta-method variances added, on the log scale).
        "CauseSpecificNHPP": (
            Bound("cif_cb", point="cif", per_cause=True),
            Bound("iif_cb", point="iif", per_cause=True),
            Bound("mtbf_cb", point="mtbf", per_cause=True),
            *(replace(b, per_cause=True) for b in _CROW_EXACT),
            Bound("total_cif_cb", point="total_cif"),
            Bound("total_iif_cb", point="total_iif"),
            Bound("total_mtbf_cb", point="total_mtbf"),
            # The likelihood ratio (#1634): of a cause, its model's; of
            # the total, over every cause's parameters together
            Bound(
                "cif_cb",
                point="cif",
                per_cause=True,
                query=(10.0, 50.0),
                label="cif_cb[lr]",
                rtol=1e-6,
                **_LR_ONLY,
            ),
            Bound(
                "total_cif_cb",
                point="total_cif",
                query=(10.0, 50.0),
                label="total_cif_cb[lr]",
                rtol=1e-6,
                **_LR_ONLY,
            ),
        ),
        "CauseSpecificNHPP[HPP]": (
            Bound("cif_cb", point="cif", per_cause=True),
            Bound("iif_cb", point="iif", per_cause=True),
            Bound("mtbf_cb", point="mtbf", per_cause=True),
            *(
                replace(b, per_cause=True)
                for b in _HPP_EXACT
                if b.method != "param_cb"
            ),
            Bound("total_cif_cb", point="total_cif"),
            Bound("total_iif_cb", point="total_iif"),
            Bound("total_mtbf_cb", point="total_mtbf"),
        ),
        # Each cause's own model's bounds at a covariate row, and the
        # totals over the causes (variances added, on the log scale).
        "CauseSpecificProportionalIntensity": (
            Bound("cif_cb", point="cif", per_cause=True),
            Bound("iif_cb", point="iif", per_cause=True),
            Bound("mtbf_cb", point="mtbf", per_cause=True),
            Bound("total_cif_cb", point="total_cif"),
            Bound("total_iif_cb", point="total_iif"),
            Bound("total_mtbf_cb", point="total_mtbf"),
            # The likelihood ratio over every cause's parameters (#1634)
            Bound(
                "total_cif_cb",
                point="total_cif",
                query=(10.0, 50.0),
                label="total_cif_cb[lr]",
                rtol=1e-6,
                **_LR_ONLY,
            ),
        ),
        # The delta method on each function and parameter, and the
        # likelihood ratio over every type's parameters and theta.
        "CauseSpecificFrailty": (
            # (of the numbers of events of two types by an age)
            *(
                Bound(
                    "correlation_cb",
                    kind="summary",
                    query=((25.0, [0.5], "a", "b"), (55.0, [1.0], "a", "b")),
                    kwargs={"method": how},
                    wald=how == "wald",
                    rtol=1e-8 if how == "wald" else 1e-3,
                    slow=how != "wald",
                    label=f"correlation_cb[{how}]",
                )
                for how in ("wald", "lr")
            ),
            Bound("cif_cb", point="cif", per_cause=True),
            Bound("iif_cb", point="iif", per_cause=True),
            Bound("total_cif_cb", point="total_cif"),
            Bound("total_iif_cb", point="total_iif"),
            Bound(
                "total_cif_cb",
                point="total_cif",
                query=(10.0, 50.0),
                label="total_cif_cb[lr]",
                rtol=1e-6,
                **_LR_ONLY,
            ),
            _PARAM_CB,
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "lr"},
                label="param_cb[lr]",
                wald=False,
                nan_ok=True,
                rtol=1e-3,
                slow=True,
            ),
        ),
        # Each cause's robust bounds (its AndersenGill model's), and the
        # total's from the items' summed influences, on both scales.
        "CauseSpecificAndersenGill": tuple(
            Bound(
                name,
                point=point,
                per_cause=per_cause,
                kwargs={"bound_type": bound_type},
                label=f"{name}[{bound_type}]",
            )
            for name, point, per_cause in (
                ("cif_cb", "cif", True),
                ("total_cif_cb", "total_cif", False),
            )
            for bound_type in ("log", "plain")
        ),
    }
    spec = fixed.get(case.name) or fixed.get(cls)
    if spec is not None:
        return spec
    if cls == "Parametric":
        if case.name in _NO_COVARIANCE:
            return ()
        if case.name in _PROBABILITY_MODELS:
            return tuple(
                Bound(
                    "param_cb",
                    kind="param",
                    kwargs={"method": method},
                    label=f"param_cb[{method}]",
                    # Clopper-Pearson's, Jeffreys' (onto the posterior
                    # median) and the likelihood-ratio interval do not
                    # close onto the estimate as alpha_ci -> 1.
                    wald=method == "wald",
                )
                for method in ("exact", "wald", "lr", "jeffreys")
            )
        return _parametric_bounds(case)
    of_class = {
        "NonParametric": _nonparametric_bounds,
        "CopulaModel": _copula_bounds,
        "CopulaRegressionModel": _copula_regression_bounds,
    }.get(cls)
    if of_class is not None:
        return of_class(case)
    if cls == "CompetingRisks":
        return _competing_risks_bounds()
    if cls in (
        "ParametricCompetingRisks",
        "ParametricCompetingRisksRegression",  # (at covariate rows)
    ):
        # Wald bounds on each cause's cumulative incidence (logit) and the
        # all-cause sf / ff / Hf (log H); a cause's net sf / ff / Hf is
        # its own model's cb. (Its method="lr" and "bootstrap", the
        # cause's own, are swept on the Parametric cases: the cb_transform
        # sweep calls a per-cause bound without its cause. A joint fit's,
        # over the joint likelihood, are checked in
        # test_parametric_competing_risks_interval.py.)
        return (
            Bound("cb", on=("cif",), per_cause=True, label="cb[cif]"),
            Bound("cb", on=_ON_SURVIVAL, label="cb[all-cause]"),
            Bound("cb", on=_ON_SURVIVAL, per_cause=True, label="cb[net]"),
            *_first_failure_bounds(
                case.Z if cls == "ParametricCompetingRisksRegression" else None
            ),
        ) + (
            # Each cause's restricted mean time lost to two horizons
            # (a logit interval on rmtl / tau, inside (0, tau)).
            (
                Bound(
                    "rmtl",
                    kind="summary",
                    sides=False,
                    query=(("a", 10.0), ("b", 20.0)),
                ),
            )
            if cls == "ParametricCompetingRisks"
            else ()
        )
    if cls == "MixtureModel":
        # Wald (#651), the profile likelihood ratio and the case bootstrap
        # (#1633); BCa is declared in registry_bound_methods.
        lr = dict(kwargs={"method": "lr"}, wald=False, rtol=1e-3, slow=True)
        boot = dict(
            kwargs={"method": "bootstrap", **_BOOT}, wald=False, slow=True
        )
        return (
            Bound("cb", on=_ON_ALL),
            _PARAM_CB,
            # The median falls in the gap between the components, where
            # the density is small and the quantile's standard error 24
            # times the quantile: at alpha_ci -> 1 the interval is the
            # estimate +- 3e-5 of it.
            Bound("quantile_cb", point="qf", rtol=1e-3),
            Bound("param_cb", kind="param", label="param_cb[lr]", **lr),
            Bound("cb", on=_ON_ALL, query=(5.0, 22.0), label="cb[lr]", **lr),
            Bound(
                "quantile_cb",
                point="qf",
                query=(0.1, 0.9),
                label="quantile_cb[lr]",
                **lr,
            ),
            Bound(
                "param_cb", kind="param", label="param_cb[bootstrap]", **boot
            ),
            Bound(
                "cb",
                on=_ON_ALL,
                query=(5.0, 22.0),
                label="cb[bootstrap]",
                **boot,
            ),
            Bound(
                "quantile_cb",
                point="qf",
                query=(0.1, 0.9),
                label="quantile_cb[bootstrap]",
                **boot,
            ),
            Bound("cs_cb", kind="summary", query=_window_query(case)),
            Bound("mean_cb", kind="summary", query=((),)),
            Bound(
                "cs_cb",
                kind="summary",
                query=_window_query(case)[:1],
                label="cs_cb[lr]",
                **lr,
            ),
            Bound(
                "mean_cb",
                kind="summary",
                query=((),),
                label="mean_cb[lr]",
                **lr,
            ),
            *_RESIDUAL_BOUNDS,
        )
    if cls == "DistributionalRegressionModel":
        # The parametric regressions' bounds, and each row's parameter
        regression = replace(
            case,
            model_class="surpyval.univariate.regression."
            "ParametricRegressionModel",
        )
        return _bounds(regression) + _parameter_bounds(case)
    if cls == "ParametricRegressionModel":
        wald = (
            Bound("cb", on=_ON_ALL),
            _PARAM_CB,
            Bound(
                "quantile_cb",
                point="qf",
                kwargs={"method": "wald"},
                label="quantile_cb[wald]",
                # A baseline on the whole line has its quantile bounded on
                # its own scale, where an interval at alpha_ci -> 1 is
                # the estimate +- 1.25e-6 standard errors: more than 1e-5
                # of a quantile near 0 (GumbelAFT's qf(0.05), -0.147).
                rtol=1e-4 if case.name.startswith(_WHOLE_LINE) else 1e-8,
            ),
            # The restricted mean at the first covariate row
            Bound(
                "rmst_cb",
                kind="summary",
                kwargs={"method": "wald"},
                query=((_rmst_tau(case), np.asarray(case.Z, float)[:1]),),
                label="rmst_cb[wald]",
            ),
            # The mean life at the first covariate row
            Bound(
                "mean_cb",
                kind="summary",
                kwargs={"method": "wald"},
                query=((np.asarray(case.Z, float)[:1],),),
                label="mean_cb[wald]",
            ),
            Bound(
                "cs_cb",
                kind="summary",
                kwargs={"method": "wald"},
                query=_window_query(case, np.asarray(case.Z, float)[:1]),
                label="cs_cb[wald]",
            ),
        )
        if case.name not in _REGRESSION_LR_X:
            return (*wald, *_whole_line_ah_mean(case))
        lr = dict(
            kwargs={"method": "lr"},
            wald=False,
            nan_ok=True,
            rtol=1e-3,
            slow=True,
        )
        boot = dict(
            kwargs={"method": "bootstrap", **_BOOT},
            wald=False,
            slow=True,
        )
        lr_bounds = (
            Bound(
                "cb",
                on=_ON_ALL,
                query=_REGRESSION_LR_X[case.name],
                label="cb[lr]",
                **lr,
            ),
            Bound("param_cb", kind="param", label="param_cb[lr]", **lr),
            Bound("quantile_cb", point="qf", label="quantile_cb[lr]", **lr),
            Bound(
                "mean_cb",
                kind="summary",
                query=((np.asarray(case.Z, float)[:1],),),
                label="mean_cb[lr]",
                **lr,
            ),
            Bound(
                "cs_cb",
                kind="summary",
                query=_window_query(case, np.asarray(case.Z, float)[:1]),
                label="cs_cb[lr]",
                **lr,
            ),
        )
        return (
            *wald,
            *lr_bounds,
            # The bootstrap (#617, #1630): the calls with the same
            # n_boot and seed share one set of refits.
            Bound(
                "cb",
                on=_ON_ALL,
                query=_REGRESSION_LR_X[case.name],
                label="cb[bootstrap]",
                **boot,
            ),
            Bound(
                "param_cb", kind="param", label="param_cb[bootstrap]", **boot
            ),
            Bound(
                "quantile_cb",
                point="qf",
                label="quantile_cb[bootstrap]",
                **boot,
            ),
            Bound(
                "mean_cb",
                kind="summary",
                query=((np.asarray(case.Z, float)[:1],),),
                label="mean_cb[bootstrap]",
                **boot,
            ),
        )
    if cls == "FrailtyModel":
        return _COEFFICIENT_BOUNDS + _frailty_curve_bounds(case)
    if cls in ("CoxFrailtyModel", "CoxMixedEffectsModel"):
        return _cox_frailty_bounds(cls)
    if cls == "BuckleyJamesModel":
        # The percentile bootstrap (the default) and Buckley and James's
        # (1979) Wald bound.
        return (
            Bound(
                "param_cb",
                kind="coef",
                kwargs=_BOOT,
                wald=False,
            ),
            Bound(
                "param_cb",
                kind="coef",
                kwargs={"method": "wald"},
                label="param_cb[wald]",
            ),
        ) + (*_CURVE_BOOTSTRAP, _CURVE_BCA)

    if cls == "ParametricRecurrenceModel":
        return (
            Bound("cif_cb", point="cif"),
            Bound("iif_cb", point="iif"),
            Bound("mtbf_cb", point="mtbf"),
            _PARAM_CB,
            # (the faults left, for the processes with a finite number)
            *_REMAINING_FAULTS.get(case.name, ()),
            *(_CROW_EXACT if case.name == "CrowAMSAA" else ()),
            *(_HPP_EXACT if case.name == "HPP" else ()),
            *_PRM_LR.get(case.name, ()),
            *(_PRM_BOOTSTRAP if case.name == "CrowAMSAA" else ()),
            *_GROWTH_ANSWERS,
            *_TIME_TO_TARGET.get(case.name, ()),
            *((_RELEASE_TIME,) if case.name in _REMAINING_FAULTS else ()),
            *(_GROWTH_ANSWERS_LR if case.name == "GoelOkumoto" else ()),
            *_NEXT_FAILURE.get(case.name, ()),
            *(_NEXT_FAILURE_LR if case.name == "CrowAMSAA" else ()),
            *(_NEXT_FAILURE_EXACT if case.name == "HPP" else ()),
        )
    if cls == "ProportionalIntensityModel":
        # The likelihood ratio swept on the NHPP baseline's (#1634); the
        # HPP's, and the bootstrap, declared in registry_bound_methods.py
        lr = (
            (
                Bound(
                    "cif_cb",
                    point="cif",
                    query=(10.0, 50.0),
                    label="cif_cb[lr]",
                    rtol=1e-6,
                    **_LR_ONLY,
                ),
                Bound(
                    "param_cb", kind="param", label="param_cb[lr]", **_LR_ONLY
                ),
            )
            if case.name == "ProportionalIntensityNHPP"
            else ()
        )
        return (
            Bound("cif_cb", point="cif"),
            Bound("iif_cb", point="iif"),
            _PARAM_CB,
            *lr,
        )
    if cls in ("RenewalModel", "RenewalRegressionModel"):
        # The delta method and the profile likelihood on every parameter
        # (#1634). A restoration parameter fitted on the edge of its range
        # (the fixtures' q of 0, rho of 1; all but the G1's) has no Wald
        # bound: nan, with a warning naming method='lr'.
        return (
            replace(
                _PARAM_CB,
                nan_ok=case.name
                not in (
                    "GeneralizedOneRenewal",
                    "ProportionalIntensityG1Renewal",
                ),
            ),
            Bound("param_cb", kind="param", label="param_cb[lr]", **_LR_ONLY),
            *(
                Bound(
                    method,
                    kind="summary",
                    query=((point,),),
                    nan_ok=case.name != "GeneralizedOneRenewal",
                )
                for method, point in _RENEWAL_NEXT
            ),
            *(
                Bound(
                    method,
                    kind="summary",
                    query=((point,),),
                    label=f"{method}[lr]",
                    **_LR_ONLY,
                )
                for method, point in _RENEWAL_NEXT
            ),
        )
    if cls in ("NonParametricCounting", "TerminalMCF"):
        return _mcf_bounds()
    if cls == "CauseSpecificMCF":
        return _mcf_bounds(per_cause=True)
    if cls == "DegradationModel":
        # A new unit's first three readings, still below the threshold.
        d = path_data()
        unit = (d["x"][:3], d["y"][:3])
        return (
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"method": "wald"},
                label="cb[wald]",
            ),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={
                    "method": "bootstrap",
                    "n_boot": 10,
                    "random_state": 1,
                },
                wald=False,
                slow=True,
                label="cb[bootstrap]",
            ),
            # the BCa interval of the same refits (the jackknife over the
            # units)
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"method": "bca", "n_boot": 10, "random_state": 1},
                wald=False,
                slow=True,
                label="cb[bca]",
            ),
            # The quantiles, where the survival's own bound is 1 - p, and by
            # the refits' own.
            Bound("quantile_cb", point="qf", rtol=1e-6),
            Bound(
                "quantile_cb",
                point="qf",
                kwargs={
                    "method": "bootstrap",
                    "n_boot": 10,
                    "random_state": 1,
                },
                wald=False,
                slow=True,
                label="quantile_cb[bootstrap]",
            ),
            Bound(
                "predict_rul",
                kind="rul",
                kwargs={"n_samples": 4000, "random_state": 1},
                sides=False,
                # Documented: a remaining life is negative once the unit
                # has most likely crossed the threshold.
                in_range=False,
                query=(unit,),
                rtol=1e-2,
            ),
        ) + _induced_bounds(case)
    if cls == "JointModel":
        # The likelihood-ratio and bootstrap bounds (#1637) are declared
        # in registry_bound_methods: each searches or refits per call.
        return (
            Bound(
                "cb",
                on=("sf", "ff"),
                kwargs=dict(case.call_kwargs or JOINT_ITEM),
            ),
            # The age at which the survival's own bound is 1 - p.
            Bound(
                "quantile_cb",
                point="qf",
                query=(0.1, 0.5),
                kwargs=dict(case.call_kwargs or JOINT_ITEM),
                rtol=1e-6,
                nan_ok=True,
                slow=True,
            ),
            Bound("param_cb", kind="param"),
        )
    if cls == "DestructiveDegradationModel":
        # Every bootstrap call refits the model n_boot times; the Wald and
        # likelihood-ratio bounds are on z(t) (#1633); the BCa interval
        # of the same refits, with the jackknife over the specimens.
        return (
            Bound(
                "cb",
                on=("sf", "ff"),
                kwargs={"n_boot": 10, "random_state": 1},
                wald=False,
                slow=True,
            ),
            Bound(
                "cb",
                on=("sf", "ff"),
                kwargs={"method": "bca", "n_boot": 10, "random_state": 1},
                wald=False,
                slow=True,
                label="cb[bca]",
            ),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"method": "wald"},
                label="cb[wald]",
            ),
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"method": "lr"},
                wald=False,
                rtol=1e-3,
                label="cb[lr]",
            ),
        ) + _LIFE_AND_PARAMETER_BOUNDS
    if cls in ("WienerProcessModel", "GammaProcessModel"):
        return _LIFE_BOUNDS + (
            # Wald bounds from the fit's covariance (#666); the profile
            # likelihood and the path bootstrap (#1633)
            Bound("cb", on=_ON_SURVIVAL),
            _PARAM_CB,
            Bound(
                "cb",
                on=_ON_SURVIVAL,
                kwargs={"method": "lr"},
                wald=False,
                rtol=1e-3,
                label="cb[lr]",
            ),
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "lr"},
                wald=False,
                rtol=1e-3,
                label="param_cb[lr]",
            ),
            Bound(
                "cb",
                on=("sf", "ff"),
                kwargs={"method": "bootstrap", **_BOOT},
                wald=False,
                slow=True,
                label="cb[bootstrap]",
            ),
            Bound(
                "param_cb",
                kind="param",
                kwargs={"method": "bootstrap", **_BOOT},
                wald=False,
                slow=True,
                label="param_cb[bootstrap]",
            ),
            Bound(
                "predict_rul",
                kind="rul",
                sides=False,
                query=((0.0,), (40.0,), (80.0,)),
                rtol=1e-6,
            ),
        )
    return ()


# interp= values: the documented ones, and the other scipy interp1d
# kinds the non-parametric functions are documented to accept.
_NP_INTERP: tuple[str, ...] = ("step", "linear", "cubic")
_NP_INTERP += ("nearest", "zero", "slinear", "quadratic", "previous", "next")
_INTERP = {
    "KaplanMeier": _NP_INTERP,
    "NelsonAalen": _NP_INTERP,
    "FlemingHarrington": _NP_INTERP,
    "Turnbull": _NP_INTERP,
    "NonParametricCounting": ("step", "linear"),
    "CauseSpecificMCF": ("step", "linear"),
    "TerminalMCF": ("step", "linear"),
    "PanelCountMCF": ("step", "linear"),
    "CauseSpecificPanelCountMCF": ("step", "linear"),
    # Its baselines are steps: interp= takes "step" only (#416).
    "CompetingRisksProportionalHazards[Cox]": ("step",),
}

# Estimation options. ``estimators`` are swept on the case's fixture;
# the agreement sweep adds the values in ``_LARGE_ONLY`` (the method of
# moments needs uncensored data, so it is refused on the fixtures) and
# refits the large sample of ``large`` (a function of the fitted model).
N_LARGE = 1000
_U_LARGE = (np.arange(1, N_LARGE + 1) - 0.5) / N_LARGE


def _quantile_sample(model):
    """A deterministic 'sample' of the model: its quantiles."""
    return {"x": np.asarray(model.qf(_U_LARGE), float)}


def _parametric_estimators(case):
    fitter = getattr(sp, case.name)
    how = ["MLE", "MPS", "MSE", "MPP"]
    if fitter.discrete:
        how.remove("MPS")  # documented: MPS needs a continuous CDF
    if not fitter.supports_mpp:
        how.remove("MPP")  # documented: not fitted by probability plotting
    return {"how": tuple(how)}


def _censored_sample(model):
    # Weibull(10, 2) quantiles, every fifth one right censored.
    x = quantiles(N_LARGE)
    return {"x": x, "c": (np.arange(N_LARGE) % 5 == 4).astype(int)}


def _cox_sample(model):
    size = 400
    z0 = np.tile([0.0, 1.0], size // 2)
    z1 = np.round(np.linspace(-1.0, 1.0, size), 3)
    life = quantiles(size, 1.0, 2.0)[scramble(size)]
    # Rounded to one decimal, so there are ties for the methods to handle.
    x = np.round(10.0 * np.exp(-0.5 * z0 + 0.3 * z1) * life, 1)
    c = (np.arange(size) % 7 == 0).astype(int)
    return {"x": x, "Z": np.column_stack([z0, z1]), "c": c}


def _cr_sample(model, with_Z=True):
    size = 480
    x = np.round(quantiles(size, 10.0, 1.5), 1)
    e = np.array(["a", "b", "a", None] * (size // 4), dtype=object)
    d = {"x": x, "e": e[scramble(size)]}
    if with_Z:
        Z = np.tile([0.0, 1.0, 1.0], size // 3)[:, None]
        d["Z"] = Z[scramble(size)]
    return d


def _recurrent_sample(model):
    data = model.time_terminated_simulation_data(
        60.0, items=40, random_state=1
    )
    return {"x": data.x, "i": data.i, "c": data.c, "n": data.n}


def _copula_sample(model):
    return {"x": model.random(800, random_state=1)}


_PLAIN_CONTINUOUS: tuple[str, ...] = (
    "Weibull",
    "Exponential",
    "Gamma",
    "LogNormal",
)
_PLAIN_CONTINUOUS += ("LogLogistic", "ExpoWeibull", "Rayleigh", "Normal")
_PLAIN_CONTINUOUS += ("GeneralizedGamma", "Gompertz", "InverseGaussian")
_PLAIN_CONTINUOUS += ("BirnbaumSaunders",)
_PLAIN_CONTINUOUS += ("Gumbel", "GumbelLEV", "Logistic", "Uniform")
_PLAIN_DISCRETE: tuple[str, ...] = ("Poisson", "Geometric", "NegativeBinomial")
_PLAIN_DISCRETE += ("DiscreteWeibull",)
# The agreement sweeps run on a pull request for these; the rest are slow.
_FAST_ESTIMATORS: tuple[str, ...] = (
    "Weibull",
    "LogNormal",
    "Poisson",
    "Turnbull",
    "CoxPH",
)
_FAST_ESTIMATORS += ("GumbelCopula", "CrowAMSAA")


def _estimators(case):
    """(estimators, large-only values, large sample) of ``case``."""
    name = case.name
    if name == "GeneralizedF":
        # how="MOM" refuses, as documented: the higher moments of its
        # power-law tail may not exist
        return _parametric_estimators(case), {}, _quantile_sample
    if name in _PLAIN_CONTINUOUS + _PLAIN_DISCRETE:
        return (
            _parametric_estimators(case),
            {"how": ("MOM",)},
            _quantile_sample,
        )
    if name == "Turnbull":
        est = ("Kaplan-Meier", "Nelson-Aalen", "Fleming-Harrington")
        return {"turnbull_estimator": est}, {}, _censored_sample
    if name == "CoxPH":
        methods = ("breslow", "efron", "exact", "kalbfleisch-prentice")
        return {"tie_method": methods}, {}, _cox_sample
    if name == "CompetingRisksProportionalHazards[Cox]":
        return {"tie_method": ("efron", "breslow")}, {}, _cr_sample
    if name == "MultiStateProportionalHazards":
        return {"tie_method": ("efron", "breslow")}, {}, None
    if name == "CompetingRisks[Nelson-Aalen]":
        methods = ("Nelson-Aalen", "Kaplan-Meier")
        return (
            {"how": methods},
            {},
            functools.partial(_cr_sample, with_Z=False),
        )
    if name == "ParametricCompetingRisks":
        return {"how": ("MLE", "MPS", "MSE", "MPP")}, {}, None
    if name in ("CrowAMSAA", "Duane", "CoxLewis", *_GROWTH):
        return {"how": ("MLE", "MSE")}, {}, _recurrent_sample
    if name in ("WeibullJointPH", "WeibullJointAFT"):
        # the two-stage estimate is biased by design, so the two are not
        # compared on a large sample
        return {"how": ("MLE", "two-stage")}, {}, None
    if name == "CauseSpecificNHPP":
        return {"how": ("MLE", "MSE")}, {}, None
    if "margins=KaplanMeier" in case.name:
        # A step margin has no parameters for one joint search to
        # re-estimate: how="MLE" refuses it, saying to use "IFM".
        return {"how": ("IFM",)}, {}, None
    if case.model_class == "surpyval.multivariate.CopulaModel":
        return {"how": ("IFM", "MLE")}, {}, _copula_sample
    if case.model_class.endswith(".CopulaRegressionModel"):
        # (the two are compared on simulated data in
        # multivariate/test_copula_regression.py)
        return {"how": ("MLE", "IFM")}, {}, None
    if name == "DegradationAnalysis[linear]":
        est = {
            "how": ("MLE", "MPS", "MSE", "MPP"),
            "population_method": ("moments", "reml"),
        }
        return est, {}, None
    return {}, {}, None


# The bound sweeps run on a pull request for one or two cases of each
# family (each regression bound recomputes a numerical Hessian); the rest
# are slow.
_FAST_BOUNDS: tuple[str, ...] = (
    "Weibull",
    "Poisson",
    "Weibull[lfp]",
    "KaplanMeier",
)
_FAST_BOUNDS += ("Turnbull", "RoystonParmar", "WeibullPH", "WeibullFrailty")
_FAST_BOUNDS += ("HPP", "CrowAMSAA", "ProportionalIntensityHPP")
_FAST_BOUNDS += ("GeneralizedRenewal", "NonParametricCounting")
_FAST_BOUNDS += ("CauseSpecificMCF", "DegradationAnalysis[linear]")
_FAST_BOUNDS += ("WienerProcess", "ClaytonCopula")
_FAST_BOUNDS += ("Weibull[bayes]", "Exponential[bayes]")


# The bounds of a case whose model's family has fewer than ``_bounds``
# gives its class: a vine has no joint sf or CDF (they refuse, saying to
# estimate them from draws), so no cb on them.
_OWN_BOUNDS: dict[str, tuple[Bound, ...]] = {
    "VineCopula[D=3]": (_PARAM_CB,),
    "VineCopula[D=3,censored]": (_PARAM_CB,),
}
# The discrete-time regression: the delta method, the likelihood ratio
# (a profile with log H, or the linear predictor, held) and the case
# bootstrap, on sf, ff, Hf and hf, and on each parameter.
_DISCRETE_TIME_BOUNDS = tuple(
    Bound(
        method,
        kind=kind,
        on=("sf", "ff", "Hf", "hf") if kind == "function" else (),
        kwargs={"method": how, **(_BOOT if how == "bootstrap" else {})},
        wald=how == "wald",
        rtol=1e-8 if how != "lr" else 1e-6,
        label=f"{method}[{how}]",
    )
    for method, kind in (("cb", "function"), ("param_cb", "param"))
    for how in ("wald", "lr", "bootstrap")
)
_OWN_BOUNDS["DiscreteTimeRegression"] = _DISCRETE_TIME_BOUNDS
_OWN_BOUNDS["DiscreteTimeRegression[logit,constant]"] = _DISCRETE_TIME_BOUNDS
# With several causes: each cause's incidence as well, and the bounds of all
# causes together.
# (each likelihood-ratio search is over every cause's parameters: at two
# counts)
_DISCRETE_TIME_CAUSES_BOUNDS = tuple(
    replace(b, query=(2.0, 5.0)) if b.label == "cb[lr]" else b
    for b in _DISCRETE_TIME_BOUNDS
)
_DISCRETE_TIME_CAUSES_BOUNDS = (
    tuple(
        replace(
            b, on=("cif",), per_cause=True, label=b.label.replace("cb", "cif")
        )
        for b in _DISCRETE_TIME_CAUSES_BOUNDS
        if b.method == "cb"
    )
    + tuple(
        replace(
            b,
            method="iif_cb",
            point="iif",
            on=(),
            per_cause=True,
            label=b.label.replace("cb", "iif_cb"),
        )
        for b in _DISCRETE_TIME_CAUSES_BOUNDS
        if b.method == "cb"
    )
    + _DISCRETE_TIME_CAUSES_BOUNDS
)
_OWN_BOUNDS["DiscreteTimeCompetingRisks"] = _DISCRETE_TIME_CAUSES_BOUNDS
# The discrete-time multi-state model: the delta method, the likelihood
# ratio and the case bootstrap on what follows from the matrices and on
# each parameter (each likelihood-ratio search is over every transition's
# parameters: at two counts, and in the slow run; the model's own tests
# check these bounds in every run).
_DISCRETE_TIME_STATES_BOUNDS = _multistate_bounds((None,)) + tuple(
    Bound(
        method,
        point=point,
        per_cause=True,
        kwargs={"method": how, **(_BOOT if how == "bootstrap" else {})},
        wald=how == "wald",
        # (the counts spent in a state are not a probability)
        in_range=method != "length_of_stay_cb",
        rtol=1e-6 if how == "lr" else 1e-8,
        label=f"{method}[{how}]",
        query=(2.0, 3.0) if how == "lr" else (),
        slow=how == "lr",
    )
    for method, point in (
        ("cb", "occupancy"),
        ("length_of_stay_cb", "length_of_stay"),
        ("probability_of_reaching_cb", "probability_of_reaching"),
    )
    for how in ("wald", "lr", "bootstrap")
    if (method, how) != ("cb", "wald")
)
_DISCRETE_TIME_STATES_BOUNDS += tuple(
    b for b in _DISCRETE_TIME_BOUNDS if b.method == "param_cb"
)
_OWN_BOUNDS["DiscreteTimeMultiState"] = _DISCRETE_TIME_STATES_BOUNDS
# (a free baseline has no bounds where a unit can be in a state on a count
# with no unit at risk of leaving it, documented)
_OWN_BOUNDS["DiscreteTimeMultiState[free]"] = tuple(
    replace(b, nan_ok=b.kind != "param") for b in _DISCRETE_TIME_STATES_BOUNDS
)
_OWN_BOUNDS["DiscreteTimeMultiState[logit,log,reset]"] = (
    _DISCRETE_TIME_STATES_BOUNDS
)
_OWN_BOUNDS["DiscreteTimeCompetingRisks[logit,constant]"] = (
    _DISCRETE_TIME_CAUSES_BOUNDS
)


# The competing-risks shared frailty: each cause's incidence and the
# all-cause functions, by the delta method, the profile likelihood ratio
# (which integrates the incidence at every step, some 10 s a point: two
# times, and not again with delayed entry) and the cluster bootstrap, and each
# parameter.
_CAUSES_FRAILTY_BOUNDS = tuple(
    Bound(
        method,
        kind="param" if method == "param_cb" else "function",
        on=on,
        per_cause=on == ("cif",),
        kwargs={"method": how, **(_BOOT if how == "bootstrap" else {})},
        wald=how == "wald",
        nan_ok=method == "param_cb",
        rtol=1e-8 if how != "lr" else 1e-3,
        slow=how != "wald",
        label=f"{label}[{how}]",
        query=(2.0, 10.0) if method == "cb" and how == "lr" else (),
    )
    for method, on, label in (
        ("cb", ("cif",), "cif"),
        ("cb", ("sf", "ff", "Hf"), "cb"),
        ("param_cb", (), "param_cb"),
    )
    for how in ("wald", "lr", "bootstrap")
)
# The time to the first failure and each cause's rate, by the delta method and
# the likelihood ratio (at a point or two; the bootstraps in
# registry_bound_methods)
_BY_THE_RATIO: dict[str, Any] = {
    "kwargs": {"method": "lr"},
    "wald": False,
    "slow": True,
    "rtol": 1e-3,
}
_CAUSES_FRAILTY_BOUNDS += tuple(
    Bound(
        method,
        point=point,
        per_cause=point == "iif",
        label=f"{method}[lr]" if how else method,
        query=at if how else (),
        **how,
    )
    for how in ({}, _BY_THE_RATIO)
    for method, point, at in (
        ("quantile_cb", "qf", (0.1,)),
        ("iif_cb", "iif", (5.0, 10.0)),
    )
)
_OWN_BOUNDS["CompetingRisksFrailty"] = _CAUSES_FRAILTY_BOUNDS
# (with a late entry in every group the region at 99% has no end, and the
# rate no bounds there, documented)
_OWN_BOUNDS["CompetingRisksFrailty[entry]"] = tuple(
    replace(b, nan_ok=b.nan_ok or b.label == "iif_cb[lr]")
    for b in _CAUSES_FRAILTY_BOUNDS
    if b.label != "cif[lr]"
)


def _induced_bounds(case):
    """The bounds on the failure probability induced by a path linear in
    its parameters (#1729): on its F(t), ``induced_ff``; the power path's
    case refuses them, naming ``induced_life``."""
    if "power" in case.name:
        return ()
    lr = Bound(
        "induced_cb",
        point="induced_ff",
        kwargs={"on": "ff", "method": "lr"},
        wald=False,
        slow=True,
        label="induced_cb[lr]",
    )
    if "linear" not in case.name:
        # The spline case's maximum-likelihood Sigma is singular: there
        # the Wald and bootstrap bounds are refused, as documented, which
        # the cb_method sweep checks.
        return (lr,)
    # The linear case's Sigma is inside its range: every kind is swept
    # (tests/degradation/test_induced_cb.py checks each by hand).
    return (
        Bound(
            "induced_cb",
            point="induced_ff",
            kwargs={"on": "ff", "method": "wald"},
            label="induced_cb[wald]",
        ),
        lr,
        Bound(
            "induced_cb",
            point="induced_ff",
            kwargs={
                "on": "ff",
                "method": "bootstrap",
                "n_boot": 10,
                "random_state": 1,
            },
            wald=False,
            slow=True,
            label="induced_cb[bootstrap]",
        ),
        Bound(
            "induced_cb",
            point="induced_ff",
            kwargs={
                "on": "ff",
                "method": "bca",
                "n_boot": 10,
                "random_state": 1,
            },
            wald=False,
            slow=True,
            label="induced_cb[bca]",
        ),
    )


def _with_options(case):
    estimators, large_only, large = _estimators(case)
    bounds = _OWN_BOUNDS.get(case.name) or _bounds(case)
    if case.name not in _FAST_BOUNDS:
        bounds = tuple(replace(b, slow=True) for b in bounds)
    slow = case.slow
    if large is not None and case.name not in _FAST_ESTIMATORS:
        slow = slow | {"estimators_agree"}
    exclude = case.exclude
    if case.name in _NO_COVARIANCE:
        exclude = {
            **exclude,
            "cb_declared": "no covariance: cb and param_cb raise "
            "ValueError, as documented",
        }
    if case.name in _PROBABILITY_MODELS:
        exclude = {
            **exclude,
            "cb_declared": "#580: cb, quantile_cb and mean_cb raise "
            "ValueError, as documented: the bounds are on p (param_cb, "
            "swept)",
        }
    return replace(
        case,
        exclude=exclude,
        bounds=bounds,
        interp=_INTERP.get(case.name, ()),
        estimators=estimators,
        estimators_large=large_only,
        large=large,
        slow=frozenset(slow),
    )


CASES = [_with_options(c) for c in CASES]


# ---------------------------------------------------------------------------
# Convergence (test_convergence.py): how each case's fit is starved, or why
# it cannot be
# ---------------------------------------------------------------------------
# A starved start is the fitted value times FAR (a millionth of the way
# into a bounded range): far enough that a search stopping where the
# gradient first looks flat stops short of the maximum.
FAR = 1e6


def _far(value, bound):
    lo, hi = bound
    return value * FAR if hi is None else lo + (hi - lo) / FAR


def _parametric_start(model):
    """The fitted parameters with the first one unbounded above (else the
    first) moved :data:`FAR` away, in ``init``'s order."""
    bounds = model.dist.bounds
    k = next((i for i, b in enumerate(bounds) if b[1] is None), 0)
    params = np.array(model.params, dtype=float)
    params[k] = _far(params[k], bounds[k])
    start = ([model.gamma] if model.offset else []) + list(params)
    start += [model.lfp_p] if model.lfp else []
    return start + ([model.f0] if model.zi else [])


def _scaled_start(params, k=0):
    start = np.array(params, dtype=float)
    start[k] *= FAR
    return start


def _far_start(case, start):
    """Refit ``case`` from ``init=start(model)``, ``model`` its fit to the
    fixture."""
    return lambda d: case.fit({**d, "init": start(_fitted(case.name))})


def _no_event_level(d):
    """The first covariate is 1 on exactly the censored rows: a group with
    no events, whose coefficient the likelihood drives to infinity."""
    out = dict(d)
    Z = np.array(d["Z"], dtype=float)
    if "e" in d:
        Z[:, 0] = [e is None for e in d["e"]]
    elif "case" in d:
        Z[:, 0] = np.asarray(d["case"]) == 0
    else:
        Z[:, 0] = np.asarray(d["c"]) == 1
    out["Z"] = Z
    return out


def _no_recurrent_level(d):
    """The units of the upper level of the covariate without their
    recurrent events, their ends kept."""
    Z = np.asarray(d["Z"], dtype=float)[:, 0]
    keep = (Z < Z.max()) | (np.asarray(d["c"]) == 1)
    return {k: np.asarray(v)[keep] for k, v in d.items()}


def _comonotone(d):
    """The second coordinate half the first: dependence at its limit."""
    x = np.array(d["x"], dtype=float)
    x[:, 1] = x[:, 0] / 2
    return {**d, "x": x}


def _all_comonotone(d):
    """Every coordinate a multiple of the first: one parameter for every
    pair of series is at its limit only when every pair is (one
    concordant pair among discordant ones has a finite maximum)."""
    x = np.array(d["x"], dtype=float)
    return {**d, "x": x[:, :1] / np.arange(1.0, x.shape[1] + 1)}


def _noise_free(y):
    """Degradation readings exactly on a path: no noise to estimate."""
    return lambda d: {**d, "y": y(np.asarray(d["x"], dtype=float))}


def _separated_panel(d):
    """A two-level covariate whose level 0 counted no events: its
    coefficient runs to infinity (a panel count has no ``c``)."""
    events = np.asarray(d["Z"], dtype=float)[:, 0] > 0
    return {
        **d,
        "n": np.where(events, d["n"], 0.0),
        "Z": events[:, None].astype(float),
    }


#: The parameter a fit is started a million times too large in, by model
#: class: a clock's exchange rate, a life's scale.
_RUN_OFF = {
    "EquivalenceModel": lambda m: len(m.dist.parameter_names),
    "ServiceAgeingModel": lambda m: 0,
}


def _starve(case):
    """How ``case``'s fit is starved (see ``Case.starve``), or ``None``."""
    name, fit = case.name, case.fit
    cls = case.model_class.rsplit(".", 1)[-1]
    if name in (
        "Turnbull",
        "BuckleyJames",
        "RankAFT",
        "RankAFT[logrank]",
        "CompetingRisks[interval]",
        "CoxAalen",
    ):
        # (CompetingRisks[interval]: the self-consistency EM of the NPMLE;
        # CoxAalen: the Newton steps for its multiplicative coefficients)
        return lambda d: fit({**d, "max_iter": 1})
    if name.startswith("WeibullAL"):
        # The life model's first parameter (the first is a fixed
        # placeholder, the second the Weibull shape).
        return _far_start(case, lambda m: _scaled_start(m.params, 2))
    if cls in (
        "ParametricRegressionModel",
        "DistributionalRegressionModel",
        "FrailtyModel",
        "SemiParametricRegressionModel",
        "CaseCohortModel",
        "NestedCaseControlModel",
        "FineGrayModel",
        "ProportionalOddsModel",
        "IntervalCoxPHModel",
        # (CoxPH's full likelihood, for interval-censored rows)
        "CoxNPMLEModel",
        "CoxFrailtyModel",
        "CoxMixedEffectsModel",
        "RecurrentCoxModel",
        "RecurrentCoxFrailtyModel",
        "CauseSpecificFrailty",
        # (each failure mode's Andersen-Gill fit)
        "CauseSpecificAndersenGill",
        "MultiStateProportionalHazards",
        # (each transition's regression: a group with no events)
        "ParametricMultiStateRegression",
        "CompetingRisksProportionalHazards",
        "ParametricCompetingRisksRegression",
        "CompetingRisksFrailty",
    ):
        return lambda d: fit(_no_event_level(d))
    if name == "Logistic":
        # The scale, not the location: from a far location the fit
        # recovers with scipy 1.17 but stops short with 1.18, so only a
        # far scale fails the same way everywhere.
        return _far_start(case, lambda m: _scaled_start(m.params, 1))
    if cls == "Parametric":
        return _far_start(case, _parametric_start)
    if cls == "MixtureModel":
        # One component's data a point mass: its shape runs to infinity.
        return lambda d: fit({**d, "x": np.r_[np.full(10, 3.0), d["x"][10:]]})
    if cls == "ParametricCompetingRisks":
        # Every cause-b failure at one time, after every other unit: no
        # maximum for its Weibull. (With units that outlast it, it has one.)
        return lambda d: fit(
            {**d, "x": np.where(d["e"] == "b", max(d["x"]) + 1.0, d["x"])}
        )
    if cls == "ParametricRecurrenceModel":
        return _far_start(case, lambda m: _scaled_start(m.params))
    if cls == "ProportionalIntensityModel":
        return _far_start(
            case, lambda m: _scaled_start(np.r_[m.params, m.coeffs])
        )
    if cls == "JointFrailtyModel":
        return _far_start(case, lambda m: _scaled_start(m.params))
    if cls in ("SharedFrailtyModel", "NestedFrailtyModel"):
        return _far_start(case, lambda m: _scaled_start(m.params))
    if cls == "CauseSpecificNHPP":
        return _far_start(case, lambda m: _scaled_start(m.models["a"].params))
    if cls == "CauseSpecificProportionalIntensity":
        # (the one init is every cause's: cause a's fit, moved)
        return _far_start(
            case,
            lambda m: _scaled_start(
                np.r_[m.models["a"].params, m.models["a"].coeffs]
            ),
        )
    if cls in ("RenewalModel", "RenewalRegressionModel"):
        # [restoration, *distribution parameters, *coefficients]: the
        # scale moved.
        return _far_start(case, lambda m: _scaled_start(m.params, 1))
    if name in _ONE_PARAMETER_ND:
        return lambda d: fit(_all_comonotone(d))
    if cls == "CopulaModel" and name != "IndependenceCopula":
        return lambda d: fit(_comonotone(d))
    if cls == "DegradationModel":
        return lambda d: fit(_noise_free(lambda x: 10.0 + 0.35 * x)(d))
    if cls in ("WienerProcessModel", "GammaProcessModel"):
        return lambda d: fit(_noise_free(lambda x: 0.5 * x)(d))
    if cls == "DestructiveDegradationModel":
        return lambda d: fit(_noise_free(lambda x: np.exp(4.0 - 0.02 * x))(d))
    if cls == "JointModel":
        return lambda d: fit(_no_event_level(d))
    if cls == "GhoshLinModel":
        return lambda d: fit(_no_recurrent_level(d))
    if cls in ("PanelCountRegression", "CauseSpecificPanelCountRegression"):
        return lambda d: fit(_separated_panel(d))
    if cls == "ExcessHazard":
        # A group with no events: its excess hazard runs to 0.
        return lambda d: fit(_no_event_level(d))
    if cls in _RUN_OFF:
        # that parameter a million times its estimate
        return _far_start(
            case, lambda m: _scaled_start(m.params, _RUN_OFF[cls](m))
        )
    return None


# The fits with nothing to starve.
_CLOSED_FORM = "a closed-form estimate: no iteration to fail"
_EXACT = "an exact (product-limit or Nelson-Aalen type) estimator"
_NO_STARVE: dict[str, str] = {
    "Exponential": _CLOSED_FORM + " (failures / total time; init is unused)",
    "Uniform": _CLOSED_FORM + " (the sample extremes; init is unused)",
    "Uniform[censored]": "solved for, a region at a time: init is unused",
    "Binomial": _CLOSED_FORM,
    "Bernoulli": _CLOSED_FORM,
    "FixedEventProbability": _CLOSED_FORM,
    "ExactEventTime": _CLOSED_FORM,
    "AdditiveHazards": _CLOSED_FORM + " (Lin-Ying: a linear system)",
    "AalenAdditive": _CLOSED_FORM + " (least squares at each event time)",
    "QuantileRegression": "a linear programme at each level, each solved "
    "exactly by the simplex method: no iteration limit or starting point",
    "QuantileRegression[portnoy]": "a linear programme at each level, each "
    "solved exactly by the simplex method: no iteration limit or starting "
    "point",
    "KaplanMeier": _EXACT,
    "NelsonAalen": _EXACT,
    "FlemingHarrington": _EXACT,
    "CompetingRisks[Nelson-Aalen]": _EXACT,
    "CompetingRisks[Kaplan-Meier]": _EXACT,
    "CompetingRisks[tl]": _EXACT,
    "NonParametricCounting": _EXACT,
    "TerminalMCF": _EXACT,
    "RelativeSurvival": _EXACT + " (observed less expected hazard)",
    "CauseSpecificMCF": _EXACT,
    "IndependenceCopula": "no dependence parameter: the margins are "
    "univariate fits, starved in their own cases",
    "AMHCopula": "the comonotone starve is no failure for it: the AMH "
    "reaches neither Frechet bound, and on such data it goes to its bound "
    "theta = 1, a valid copula, without a word (as Clayton does on "
    "countermonotone data, test_no_finite_maximum.py)",
    "InducedFailureDistribution": "a Monte Carlo of the DegradationAnalysis "
    "fit, which is starved in its own case",
    "PanelCountMCF": "no public iteration limit or starting point, and "
    "nothing to run off: the likelihood estimate maximises a concave "
    "function of the mean function's increments (the pseudo-likelihood "
    "one is a closed-form isotonic regression)",
    "CauseSpecificPanelCountMCF": "PanelCountMCF's fit of each cause, "
    "which has no public iteration limit or starting point and nothing to "
    "run off",
    "RoystonParmar": "no public iteration limit or starting point, and no "
    "data found whose fit fails (its Nelder-Mead result is not checked "
    "for convergence, only for a finite likelihood)",
}
for _kind in ("weibull", "exponential", "non-parametric"):
    _NO_STARVE[f"SurvivalTree[{_kind}]"] = (
        "no public iteration limit or starting point: the splits are "
        "bounded searches, and a leaf is fitted when first used"
    )
for _kind in ("non-parametric", "weibull"):
    _NO_STARVE[f"SurvivalTree[causes, {_kind}]"] = _NO_STARVE[
        "SurvivalTree[weibull]"
    ]
_NO_STARVE["RandomSurvivalForest"] = _NO_STARVE["SurvivalTree[weibull]"]
_NO_STARVE["RandomSurvivalForest[causes]"] = _NO_STARVE[
    "SurvivalTree[weibull]"
]


# Fits whose initial guess is already the maximum, so returning it is right.
_START_IS_MAXIMUM = (
    "the initial guess is the maximum: the Normal MLE of log x (and the "
    "share of zeros for f0)"
)


def _with_convergence(case):
    if "convergence" in case.exclude:  # not fitted to data
        return case
    if case.name in _NO_STARVE:
        reason = _NO_STARVE[case.name]
        return replace(case, exclude={**case.exclude, "convergence": reason})
    exclude = case.exclude
    if case.name in ("LogNormal", "LogNormal[zi]"):
        exclude = {**exclude, "convergence[initial guess]": _START_IS_MAXIMUM}
    # (a case may bring its own starved refit)
    return replace(case, starve=case.starve or _starve(case), exclude=exclude)


CASES = [_with_convergence(c) for c in CASES]
