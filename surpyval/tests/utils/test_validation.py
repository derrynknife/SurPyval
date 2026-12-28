"""One message for an unknown option value, everywhere (principles 2 and
21): ``'<name>' must be one of <values>; got <value>`` from
``surpyval.utils.validation.check_option``.

The same refusal used to be worded a dozen ways across the models
("bound must be ...", "`on` must be one of (...)", "Unknown
confidence-bound method ...", "cb 'on' supports ...", "how must be
...", "Method must be in [...]", "Unrecognised baseline method"), some
without the value given or the values accepted.
"""

import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import CrowAMSAA, GeneralizedRenewal
from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted
from surpyval.utils.no_maximum import maximum_line
from surpyval.utils.validation import (
    BOUND_METHODS,
    BOUNDS,
    NO_LIKELIHOOD,
    bound_owner,
    canonical_bound_method,
    check_bound_method,
    check_option,
    format_options,
    option_error,
)

X = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
C = np.array([0, 0, 1, 0, 0, 1, 0, 0])


def test_check_option_message():
    check_option("bound", "lower", BOUNDS)
    with pytest.raises(ValueError) as err:
        check_option("bound", "both", BOUNDS)
    assert str(err.value) == (
        "'bound' must be one of 'two-sided', 'lower' or 'upper'; got 'both'"
    )
    # One accepted value reads "must be", and a note follows the value.
    with pytest.raises(ValueError) as err:
        check_option("dist", "t", ("z",), "Use `bootstrap_cb`.")
    assert str(err.value) == "'dist' must be 'z'; got 't'. Use `bootstrap_cb`."


@pytest.mark.parametrize("value", [None, 1, np.array(["lower"]), ["lower"]])
def test_check_option_refuses_what_is_not_a_string(value):
    # An array is refused, not compared element-wise (which raised "The
    # truth value of an array ... is ambiguous").
    with pytest.raises(ValueError, match="'bound' must be one of"):
        check_option("bound", value, BOUNDS)


def test_format_options():
    assert format_options(("a",)) == "'a'"
    assert format_options(["a", "b"]) == "'a' or 'b'"
    assert format_options({"a": 1, "b": 2, "c": 3}) == "'a', 'b' or 'c'"
    assert str(option_error("k", 2, (None, "x"))) == (
        "'k' must be one of None or 'x'; got 2"
    )


def _weibull():
    return sp.Weibull.fit(X, C)


def _ph():
    return fitted(CASE_BY_NAME["CoxPH"])


# An unknown value of an option, model by model. Each used to give its own
# wording; every one now gives the message of ``check_option``.
def _refusals():
    """The calls, by label. (In a function: mypy checks the lambdas of a
    module-level table, and the singleton fitters look like classes to it.)"""
    return {
        "Parametric.cb bound": (lambda: _weibull().cb([2.0], bound="both")),
        "Parametric.cb on": (lambda: _weibull().cb([2.0], on="xf")),
        "Parametric.cb method": (lambda: _weibull().cb([2.0], method="boot")),
        "Parametric.cb lr bound": (
            lambda: _weibull().cb([2.0], method="lr", bound="both")
        ),
        "Parametric.param_cb bound": (
            lambda: _weibull().param_cb("alpha", bound="both")
        ),
        "Parametric.param_cb method": (
            lambda: _weibull().param_cb("alpha", method="boot")
        ),
        "Parametric.quantile_cb bound": (
            lambda: _weibull().quantile_cb(0.1, bound="both")
        ),
        "Parametric fit how": (lambda: sp.Weibull.fit(X, C, how="MXE")),
        "RoystonParmar.cb on": (
            lambda: fitted(CASE_BY_NAME["RoystonParmar"]).cb([2.0], on="hf")
        ),
        "RoystonParmar.fit scale": (
            lambda: sp.RoystonParmar.fit(X, C, scale="logit")
        ),
        "KaplanMeier.cb bound_type": (
            lambda: sp.KaplanMeier.fit(X, C).cb([2.0], bound_type="loglog")
        ),
        "KaplanMeier.band method": (
            lambda: sp.KaplanMeier.fit(X, C).band([2.0], method="eqp")
        ),
        "Turnbull turnbull_estimator": (
            lambda: sp.Turnbull.fit(X, C, turnbull_estimator="Greenwood")
        ),
        "ParametricRegression.cb on": (
            lambda: fitted(CASE_BY_NAME["WeibullPH"]).cb(
                [2.0], Z=CASE_BY_NAME["WeibullPH"].Z[0], on="xf"
            )
        ),
        "ParametricRegression.cb bound": (
            lambda: fitted(CASE_BY_NAME["WeibullPH"]).cb(
                [2.0], Z=CASE_BY_NAME["WeibullPH"].Z[0], bound="both"
            )
        ),
        "CoxPH tie_method": (
            lambda: sp.CoxPH.fit(X, Z=np.arange(8.0), c=C, tie_method="fast")
        ),
        "CoxPH residual kind": (lambda: _ph().compute_residuals("bogus")),
        "Frailty param_cb bound": (
            lambda: fitted(CASE_BY_NAME["WeibullFrailty"]).param_cb(
                "theta", bound="both"
            )
        ),
        "CompetingRisksProportionalHazards model": (
            lambda: sp.CompetingRisksProportionalHazards.fit(
                X, np.arange(8.0)[:, None], ["a", "b"] * 4, model="Weibull"
            )
        ),
        "concordance_index ties": (
            lambda: sp.metrics.concordance_index(X, C, X, ties="breslow")
        ),
        "fit_best metric": (lambda: sp.fit_best(X, C, metric="r2")),
        "NHPP how": (
            lambda: sp.recurrent.CrowAMSAA.fit([1, 2, 3, 4], how="MPS")
        ),
        "trend_test test": (
            lambda: sp.recurrent.HPP.fit(
                [1.0, 2.0, 3.0], i=[1, 1, 1]
            ).trend_test(test="nope")
        ),
        "recurrence residuals kind": (
            lambda: sp.recurrent.HPP.fit(
                [1.0, 2.0, 3.0], i=[1, 1, 1]
            ).residuals(kind="deviance")
        ),
    }


@pytest.mark.parametrize("label", sorted(_refusals()))
def test_an_unknown_option_value_has_one_message(label):
    with pytest.raises(ValueError) as err:
        _refusals()[label]()
    message = str(err.value)
    assert re.match(
        r"'\w+' must be (one of )?'[^;]+; got [^;]+(\. .*)?$", message
    ), message


def _frame():
    import pandas as pd

    return pd.DataFrame(
        {"x": X, "c": C, "z": np.arange(8.0), "e": ["a", "b"] * 4}
    )


def _no_covariates():
    df = _frame()
    return {
        "CoxPH": lambda: sp.CoxPH.fit_from_df(df, "x", c_col="c"),
        "BuckleyJames": lambda: sp.BuckleyJames.fit_from_df(
            df, "x", c_col="c"
        ),
        "CompetingRisksProportionalHazards": lambda: (
            sp.CompetingRisksProportionalHazards.fit_from_df(df, "x", "e")
        ),
        "WeibullPH": lambda: sp.WeibullPH.fit_from_df(df, "x", c_col="c"),
    }


@pytest.mark.parametrize("name", sorted(_no_covariates()))
def test_fit_from_df_without_covariates_has_one_message(name):
    # Cox, Buckley-James and the competing-risks PH model built their
    # design matrix with their own copy of ``design_matrix_from_df``, which
    # said "'Z_cols' or 'formula' cannot both be None".
    with pytest.raises(
        ValueError, match="^One of 'Z_cols' or 'formula' must be provided$"
    ):
        _no_covariates()[name]()


def _unknown_causes():
    def model(name):
        return fitted(CASE_BY_NAME[name])

    crph = "CompetingRisksProportionalHazards[Cox]"
    Z = CASE_BY_NAME[crph].Z[0]
    return {
        "ParametricCompetingRisks": lambda: model(
            "ParametricCompetingRisks"
        ).cif([1.0], event="zzz"),
        "CompetingRisksProportionalHazards.cif": lambda: model(crph).cif(
            [1.0], Z, "zzz"
        ),
        "CompetingRisksProportionalHazards.sf": lambda: model(crph).sf(
            [1.0], Z, event="zzz"
        ),
        "CompetingRisks": lambda: model("CompetingRisks[Kaplan-Meier]").sf(
            [1.0], event="zzz"
        ),
        "CauseSpecificNHPP": lambda: model("CauseSpecificNHPP").cif(
            [1.0], "zzz"
        ),
        "CauseSpecificMCF": lambda: model("CauseSpecificMCF").mcf(
            [1.0], "zzz"
        ),
    }


@pytest.mark.parametrize("name", sorted(_unknown_causes()))
def test_an_unknown_cause_has_one_message(name):
    # Worded six ways ("Unrecognised event type for this model", "Event
    # type not in model", "`event` must be one of the fitted causes ...",
    # ...), and a bare KeyError from CauseSpecificMCF.
    with pytest.raises(
        ValueError,
        match=(
            r"^Unknown cause 'zzz'; the causes are \['a', 'b'\]\. Give "
            r"'event' one of them\.$"
        ),
    ):
        _unknown_causes()[name]()


def _bad_alpha_ci():
    return {
        "KaplanMeier.band": lambda: sp.KaplanMeier.fit(X, C).band(
            [2.0], alpha_ci=1.5
        ),
        "Parametric.quantile_cb": lambda: _weibull().quantile_cb(
            0.1, alpha_ci=1.5
        ),
        "trend_test": lambda: sp.recurrent.HPP.fit([1.0, 2.0, 3.0]).trend_test(
            alpha_ci=1.5
        ),
    }


@pytest.mark.parametrize("name", sorted(_bad_alpha_ci()))
def test_an_alpha_ci_outside_zero_one_has_one_message(name):
    with pytest.raises(
        ValueError,
        match=r"^'alpha_ci' must be strictly between 0 and 1; got 1\.5",
    ):
        _bad_alpha_ci()[name]()


@pytest.mark.parametrize(
    "kwargs, name",
    [
        ({"c": [0, 1]}, "'c'"),
        ({"n": [1, 2]}, "'n'"),
        ({"tl": [0, 0]}, "'tl' and 'tr'"),
    ],
)
def test_a_column_of_the_wrong_length_has_one_message(kwargs, name):
    # "censoring flag array must be same length as variable array" and the
    # like, beside "'c' must be the same length as 'x'".
    with pytest.raises(
        ValueError, match=f"^{name} must be the same length as 'x'$"
    ):
        sp.Weibull.fit([1.0, 2.0, 3.0], **kwargs)


def _every_bound():
    """One call per method that takes ``alpha_ci`` (#647), recurrent
    models aside, as a function of the level."""

    def model(name):
        return fitted(CASE_BY_NAME[name])

    Z1 = [[0.5, 0.5]]
    return {
        "Parametric.cb": lambda a: _weibull().cb([2.0], alpha_ci=a),
        "Parametric.param_cb": lambda a: _weibull().param_cb(
            "beta", alpha_ci=a
        ),
        "Parametric.mean_cb": lambda a: _weibull().mean_cb(alpha_ci=a),
        "Parametric.cb[lr]": lambda a: _weibull().cb(
            [2.0], alpha_ci=a, method="lr"
        ),
        "NonParametric.cb": lambda a: sp.KaplanMeier.fit(X, C).cb(
            [2.0], alpha_ci=a
        ),
        "NonParametric.quantile_cb": lambda a: sp.KaplanMeier.fit(
            X, C
        ).quantile_cb(0.5, alpha_ci=a),
        "NonParametric.rmst": lambda a: sp.KaplanMeier.fit(X, C).rmst(
            5.0, alpha_ci=a
        ),
        "success_run": lambda a: sp.success_run(5, alpha_ci=a),
        "MixtureModel.param_cb": lambda a: model("MixtureModel").param_cb(
            "w_0", alpha_ci=a
        ),
        "RoystonParmar.cb": lambda a: model("RoystonParmar").cb(
            [2.0], alpha_ci=a
        ),
        "regression cb": lambda a: model("WeibullPH").cb(
            [2.0], Z1, alpha_ci=a
        ),
        "regression param_cb": lambda a: model("WeibullPH").param_cb(
            "coef_0", alpha_ci=a
        ),
        "regression summary": lambda a: model("WeibullPH").summary(alpha_ci=a),
        "CoxPH.summary": lambda a: model("CoxPH").summary(alpha_ci=a),
        "FineGray.summary": lambda a: model("FineGray").summary(alpha_ci=a),
        "Frailty.param_cb": lambda a: model("WeibullFrailty").param_cb(
            "theta", alpha_ci=a
        ),
        "Copula.param_cb": lambda a: model("ClaytonCopula").param_cb(
            "theta", alpha_ci=a
        ),
        "Copula.cb": lambda a: model("ClaytonCopula").cb(
            [[1.0, 1.0]], alpha_ci=a
        ),
        "DegradationModel.cb": lambda a: model(
            "DegradationAnalysis[linear]"
        ).cb([10.0], alpha_ci=a),
        "DestructiveDegradation.cb": lambda a: model(
            "DestructiveDegradation"
        ).cb([10.0], alpha_ci=a),
    }


@pytest.mark.parametrize("name", sorted(_every_bound()))
@pytest.mark.parametrize("alpha_ci", [1.5, -0.1, 0.0, 1.0, float("nan")])
def test_647_every_bound_refuses_a_level_outside_zero_one(name, alpha_ci):
    # They gave reversed (1.5) or nan (-0.1) bounds in silence, or a
    # root-finder's error (1.0, method="lr").
    with pytest.raises(
        ValueError, match=r"^'alpha_ci' must be strictly between 0 and 1"
    ):
        _every_bound()[name](alpha_ci)


def test_647_the_value_is_shown_plainly():
    with pytest.raises(ValueError, match=r"got 1\.5$"):
        _weibull().cb([2.0], alpha_ci=np.float64(1.5))


def test_647_a_level_above_one_half_warns_once_at_the_caller():
    import warnings

    import matplotlib

    matplotlib.use("Agg")
    model = _weibull()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb([2.0], alpha_ci=0.95)
        # plot calls get_plot_data and cb, each checking the level
        model.plot(alpha_ci=0.9)
        sp.KaplanMeier.fit(X, C).cb([2.0], alpha_ci=0.6)
    level = [w for w in caught if "significance level" in str(w.message)]
    assert [str(w.message) for w in level] == [
        "alpha_ci is the significance level: alpha_ci=0.95 gives a 5% "
        "interval; for a 95% interval pass alpha_ci=0.05.",
        "alpha_ci is the significance level: alpha_ci=0.9 gives a 10% "
        "interval; for a 90% interval pass alpha_ci=0.1.",
        "alpha_ci is the significance level: alpha_ci=0.6 gives a 40% "
        "interval; for a 60% interval pass alpha_ci=0.4.",
    ]
    assert {w.filename for w in level} == {__file__}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.cb([2.0], alpha_ci=0.5)


def test_fit_best_refuses_an_empty_include():
    # An empty include used to try the default candidates, as if it had
    # been left out.
    with pytest.raises(ValueError, match="`include` is empty"):
        sp.fit_best([1.0, 2, 3, 4, 5, 6, 7, 8], include=[])


def test_printout_says_when_the_fit_is_not_a_verified_maximum():
    # The printout of a fit whose maximum is unverified, or not finite,
    # used to read as an ordinary fit; the warning raised by fit is easy
    # to miss or filter.
    model = sp.Weibull.fit([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert model.maximum == "verified"
    assert "Maximum" not in repr(model)
    model.maximum = "unverified"
    assert "Maximum             : unverified" in repr(model)
    # (these data have a best answer, by a theorem)
    model.maximum = "no finite maximum"
    assert model.maximum_exists is True
    assert "Maximum             : none found" in repr(model)
    assert "there is a best answer elsewhere" in repr(model)


def _printed_models():
    x = [2.1, 3.4, 1.7, 6.0, 4.4, 8.3, 5.1, 2.9, 7.2, 3.8, 9.4, 1.2]
    Z = [[0.1], [1.2], [0.5], [0.3], [1.9], [0.7]] * 2
    groups, times = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5], np.cumsum(x)
    yield sp.WeibullPH.fit(x, Z=Z)
    yield sp.WeibullFrailty.fit(x, Z=Z, groups=groups)
    yield sp.CompetingRisksFrailty.fit(x, Z=Z, e=["a", "b"] * 6, groups=groups)
    yield sp.MixtureModel.fit([*x, *(np.array(x) + 40)], dist=sp.Weibull, m=2)
    yield CrowAMSAA.fit(times)
    yield GeneralizedRenewal.fit(times)


@pytest.mark.parametrize("state", ["unverified", "no finite maximum"])
def test_every_printout_with_a_local_maximum_says_the_others_too(state):
    # Regressions, frailties, mixtures and recurrence models said of a local
    # maximum that it is one, and nothing of a fit that is unverified or has
    # no finite maximum. The words are those of a univariate model.
    alone = sp.Weibull.fit([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    alone.maximum = state
    assert maximum_line(alone).strip() in repr(alone).splitlines()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        models = list(_printed_models())
    for model in models:
        # (a mixture's is local, whatever its data)
        model._no_highest_point = False
        model.maximum = "not proven"
        before = repr(model).splitlines()
        assert not [row for row in before if row.startswith("Maximum")]
        model.maximum = state
        after = repr(model).splitlines()
        said = [row for row in after if row.startswith("Maximum")]
        line = maximum_line(model).strip()
        assert line and said == [line]
        if state == "unverified":
            # nothing else is changed (a regression that runs off also
            # prints no Wald limits of its baseline)
            after.remove(line)
            assert after == before


@pytest.mark.parametrize(
    "exists, said, not_said",
    [
        (False, "none finite -- ", "not known"),
        (None, "whether other parameters are better is not known", "finite"),
        (True, "there is a best answer elsewhere", "not known"),
    ],
)
def test_a_fit_that_ran_off_prints_what_is_known(exists, said, not_said):
    # It said "none finite" of them all.
    x, z = [2.1, 3.4, 1.7, 6.0, 4.4, 8.3], [0, 1, 0, 1, 0, 1]
    for model in (sp.Weibull.fit(x), sp.WeibullPH.fit(x, Z=z)):
        model.maximum = "no finite maximum"
        model._saved_existence = (exists, "")
        assert model.maximum_exists is exists
        (line,) = [
            row for row in repr(model).splitlines() if "Maximum  " in row
        ]
        assert said in line and not_said not in line


def test_a_fit_that_runs_off_by_itself_prints_what_is_known():
    # (a fit like this one can have a better answer that is no run-off)
    x, tr = [2.4, 9.8, 8.3, 4.2, 3.8, 2.0, 2.9], [3, 10, 9, 5, 4, 3, 6]
    z, n = [0, 1, 1, 1, 0, 0, 1], [1, 3, 1, 1, 1, 3, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAH.fit(x, Z=z, tr=tr, n=n)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is None
    assert "Maximum             : none found -- " in repr(model)


def test_censoring_flag_refusal_names_interval_censoring():
    with pytest.raises(ValueError, match="interval censoring use c=2"):
        sp.Weibull.fit([1.0, 2, 3], c=[0, 5, 0])


def test_alpha_ci_as_text_is_refused_asking_for_a_number():
    model = sp.Weibull.fit([1.0, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    with pytest.raises(ValueError, match="expected a number"):
        model.cb([5.0], alpha_ci="0.05")


def test_issue_1602_unknown_cause_names_the_argument():
    from surpyval.utils.validation import unknown_cause_error

    assert "Give 'event' one of them" in str(unknown_cause_error(3, [1, 2]))
    assert "Give 'cause' one of them" in str(
        unknown_cause_error(3, [1, 2], "cause")
    )


def test_issue_1602_late_entry_names_text_times():
    # The check of delayed entry in Fine-Gray and Gray's test converted
    # with a bare np.asarray: numpy's "could not convert string to float".
    from surpyval.utils.validation import late_entry

    with pytest.raises(ValueError, match="'x' must be numbers"):
        late_entry(np.array(["a", 2, 3], dtype=object), [0, 0, 2.5])
    with pytest.raises(ValueError, match="'tl' must be numbers"):
        late_entry([1, 2, 3], ["a", 0, 0])
    with pytest.raises(ValueError, match="'x' must be numbers"):
        sp.FineGray.fit(
            x=np.array(["a", 2, 3, 4, 5, 6], dtype=object),
            Z=np.arange(6.0)[:, None],
            e=["a", "b", "a", "a", "b", "a"],
            tl=[0, 0, 2.5, 0, 0, 0],
            event="a",
        )


# ---------------------------------------------------------------------------
# check_bound_method: every bound method's ``method=`` (the strict bounds
# rule): each of 'wald', 'lr' and 'bootstrap' is offered or refused by name
# ---------------------------------------------------------------------------
class _Model:
    pass


class _Labelled:
    _bound_label = "KaplanMeier"


def _refusal(*args, **kwargs):
    with pytest.raises(ValueError) as err:
        check_bound_method(*args, **kwargs)
    return str(err.value)


def test_check_bound_method_returns_the_offered_method():
    assert check_bound_method(_Model(), "cb", "wald") == "wald"
    for how in BOUND_METHODS:
        assert check_bound_method(_Model(), "cb", how, BOUND_METHODS) == how
    assert check_bound_method("M", "cb", "bootstrap", ("bootstrap",)) == (
        "bootstrap"
    )


def test_check_bound_method_one_rule_for_the_value():
    # None is the default (the first offered), case does not matter, and
    # the other names of 'lr' mean it: one rule on every bound method.
    assert check_bound_method("M", "cb", None) == "wald"
    assert check_bound_method("M", "cb", None, ("bootstrap", "wald")) == (
        "bootstrap"
    )
    assert check_bound_method("M", "cb", "Wald") == "wald"
    assert check_bound_method("M", "cb", "BOOTSTRAP", BOUND_METHODS) == (
        "bootstrap"
    )
    for alias in ("LR", "likelihood", "Likelihood-Ratio", "profile"):
        assert check_bound_method("M", "cb", alias, ("wald", "lr")) == "lr"
        # ... and are refused as 'lr' where it is not offered
        assert "has no likelihood-ratio bound" in _refusal("M", "cb", alias)
    # a method's other values are spelt as it offers them
    assert check_bound_method(
        "M", "band", "Nair", ("hall-wellner", "nair")
    ) == ("nair")
    assert canonical_bound_method(3, ("wald",)) == 3


def test_check_bound_method_refuses_by_name_with_the_default_reason():
    # No reason given: the bound is not built, and the default (the first
    # offered) is what to use. The model is named by its class.
    assert _refusal(_Model(), "cb", "lr") == (
        "'method' must be 'wald'; got 'lr'. _Model.cb has no "
        "likelihood-ratio bound: a likelihood-ratio search is not built "
        "for it. Use method='wald' (the default)."
    ).replace("_Model", "Model")
    assert _refusal("Fit", "cif_cb", "bootstrap") == (
        "'method' must be 'wald'; got 'bootstrap'. Fit.cif_cb has no "
        "bootstrap bound: a bootstrap is not built for it. Use "
        "method='wald' (the default)."
    )
    assert _refusal("Fit", "param_cb", "wald", ("bootstrap", "lr")) == (
        "'method' must be one of 'bootstrap' or 'lr'; got 'wald'. "
        "Fit.param_cb has no Wald bound: a variance of the estimate is not "
        "built for it. Use method='bootstrap' (the default)."
    )


def test_check_bound_method_names_the_model_the_user_fitted():
    # A model that says what it is called is called that; a class is
    # named without the underscore of an internal one; a name alone is
    # used where the bound is not a model's method.
    assert "KaplanMeier.cb has no" in _refusal(_Labelled(), "cb", "lr")
    assert bound_owner(_Model()) == "Model"
    assert bound_owner("Weibull") == "Weibull"
    assert "param_cb of a count has no bootstrap bound" in _refusal(
        "param_cb of a count", "", "bootstrap"
    )
    x = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert bound_owner(sp.KaplanMeier.fit(x)) == "KaplanMeier"
    assert bound_owner(sp.NelsonAalen.fit(x)) == "NelsonAalen"
    assert bound_owner(sp.CrowAMSAA.fit(x)) == "CrowAMSAA"


def test_check_bound_method_takes_a_reason_and_an_alternative():
    # A clause alone keeps the default alternative; a pair names another.
    message = _refusal("KaplanMeier", "cb", "lr", lr=NO_LIKELIHOOD)
    assert message == (
        "'method' must be 'wald'; got 'lr'. KaplanMeier.cb has no "
        f"likelihood-ratio bound: {NO_LIKELIHOOD}. Use method='wald' (the "
        "default)."
    )
    message = _refusal(
        "KaplanMeier",
        "cb",
        "bootstrap",
        lr=NO_LIKELIHOOD,
        bootstrap=("it is a method of its own", "bootstrap_cb(x)"),
    )
    assert message == (
        "'method' must be 'wald'; got 'bootstrap'. KaplanMeier.cb has no "
        "bootstrap bound: it is a method of its own. Use bootstrap_cb(x)."
    )


@pytest.mark.parametrize("value", ["no-such", "crow", "", 1, ["wald"]])
def test_check_bound_method_refuses_any_other_value(value):
    # Not a kind of bound: the four kinds, and those this method offers.
    message = _refusal("M", "cb", value, ("wald", "lr"), bootstrap="y")
    assert message == (
        f"'method' must be one of 'wald' or 'lr'; got {value!r}. A bound "
        "is 'wald', 'lr', 'bootstrap' or 'exact' (None is the default, and "
        "case does not matter); M.cb offers 'wald' and 'lr'."
    )


def test_check_bound_method_exact_is_a_kind():
    # 'exact' (a closed-form interval) is the fourth kind: refused by
    # name where it is not offered, with the reason given or the default
    # one, and read by the one rule where it is.
    assert _refusal("M", "cb", "exact") == (
        "'method' must be 'wald'; got 'exact'. M.cb has no exact bound: no "
        "closed-form (exact) interval is built for it. Use method='wald' "
        "(the default)."
    )
    message = _refusal(
        "M", "cb", "Exact", exact=("it is a count", "method='jeffreys'")
    )
    assert message.endswith(
        "M.cb has no exact bound: it is a count. Use method='jeffreys'."
    )
    offered = ("exact", "wald", "lr", "jeffreys")
    for given in (None, "exact", "EXACT", "Exact"):
        assert check_bound_method("M", "cb", given, offered) == "exact"


def test_check_bound_method_reads_an_offered_alias_of_lr():
    # A method that spells the likelihood ratio its own way takes 'lr'
    # and the other aliases as that spelling.
    offered = ("likelihood-ratio",)
    for given in (None, "lr", "LR", "profile", "likelihood-ratio"):
        assert check_bound_method("M", "", given, offered) == (
            "likelihood-ratio"
        )


def test_check_bound_method_every_refusal_names_method_and_what_to_use():
    for offered in (("wald",), ("bootstrap",), ("wald", "lr")):
        for how in BOUND_METHODS:
            if how in offered:
                continue
            message = _refusal("M", "cb", how, offered)
            assert message.startswith("'method' must be ")
            assert "M.cb has no " in message
            assert f"Use method={offered[0]!r} (the default)." in message


# The states in which the usual alternative is itself refused: the
# refusal names one that works, or the state's own refusal comes first.
def _raises(call):
    with pytest.raises(ValueError) as err:
        call()
    return str(err.value)


def test_a_refusal_names_an_alternative_that_works_in_the_models_state():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    plain = sp.KaplanMeier.fit(x)
    with pytest.warns(UserWarning, match="effective sample size"):
        weighted = sp.KaplanMeier.fit(x, w=[1, 2, 1, 2, 1, 2.0])
    # the bootstrap of a model with its data is cb's own (D3, #1637), on
    # every function
    for on in ("sf", "Hf"):
        got = plain.cb(3.0, on=on, method="bootstrap", random_state=1)
        assert np.all(np.isfinite(got))
    # a weighted Kaplan-Meier has no bootstrap: the Wald bound, which is
    message = _raises(lambda: weighted.cb(3.0, method="bootstrap"))
    assert "not available for a fit with weights" in message
    assert message.endswith(
        "Use method='wald' (the default), whose " "variance is the robust one."
    )
    assert np.all(np.isfinite(weighted.cb(3.0)))
    # a model without its data has no bootstrap: the Wald bound, which is
    restored = sp.from_dict(plain.to_dict())
    message = _raises(lambda: restored.cb(3.0, method="bootstrap"))
    assert message.endswith("Use method='wald' (the default).")
    assert np.all(np.isfinite(restored.cb(3.0)))
    # a model with no likelihood says so before naming a Wald bound
    built = sp.CrowAMSAA.from_params(list(sp.CrowAMSAA.fit(x).params))
    for call in (
        lambda: built.cif_cb(10.0, method="lr"),
        lambda: built.iif_cb(10.0, method="lr"),
        lambda: built.param_cb("alpha", method="bootstrap"),
    ):
        assert "Likelihood inference is only available" in _raises(call)


def test_method_none_and_case_on_the_parametric_models():
    # method=None was an AttributeError on cb, quantile_cb and the rest.
    model = sp.Weibull.fit([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    for call in (
        lambda m: model.cb(3.0, method=m),
        lambda m: model.quantile_cb(0.5, method=m),
        lambda m: model.mean_cb(method=m),
        lambda m: model.param_cb("alpha", method=m),
        lambda m: model.rmst_cb(5.0, method=m),
        lambda m: model.mrl_cb(2.0, method=m),
    ):
        np.testing.assert_array_equal(call(None), call("wald"))
        np.testing.assert_array_equal(call("Wald"), call("wald"))


def test_a_probability_plot_fit_names_the_bounds_its_parameters_have():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    weibull = sp.Weibull.fit(x, how="MPP")
    message = _raises(lambda: weibull.param_cb("alpha", method="wald"))
    assert message == (
        "'method' must be one of 'bootstrap', 'bca' or 'pivotal'; got "
        "'wald'. Weibull.param_cb has no Wald bound: a probability-plotting "
        "fit (how='MPP') carries no parameter covariance. Use "
        "method='bootstrap', 'bca' or 'pivotal'."
    )
    # asked for nothing, it does not say "got 'wald'"
    message = _raises(lambda: weibull.param_cb("alpha"))
    assert message == (
        "Weibull.param_cb has no default bound here: the default, "
        "method='wald', is refused, as a probability-plotting fit "
        "(how='MPP') carries no parameter covariance. Use "
        "method='bootstrap', 'bca' or 'pivotal'."
    )
    # both are there
    for kwargs in (
        dict(method="bootstrap", n_boot=5, random_state=0),
        dict(method="pivotal", random_state=0),
    ):
        assert np.all(np.isfinite(weibull.param_cb("alpha", **kwargs)))
    # ... and the pivotal bound is named only for a family that has it
    rayleigh = sp.Rayleigh.fit(x, how="MPP")
    name = rayleigh.dist.parameter_names[0]
    message = _raises(lambda: rayleigh.param_cb(name))
    assert message.endswith("Use method='bootstrap' or 'bca'.")
    assert "pivotal" not in message
    assert np.all(
        np.isfinite(
            rayleigh.param_cb(
                name, method="bootstrap", n_boot=5, random_state=0
            )
        )
    )


def _recurrent_and_copula_bounds():
    crow = fitted(CASE_BY_NAME["CrowAMSAA"])
    mcf = fitted(CASE_BY_NAME["NonParametricCounting"])
    regression = fitted(CASE_BY_NAME["ProportionalIntensityNHPP"])
    row = np.zeros((1, np.size(regression.coeffs)))
    copula = fitted(CASE_BY_NAME["GaussianCopula[D=3]"])
    point = [[float(m.qf(0.5)) for m in copula.margins]]
    return {
        "CrowAMSAA.cif_cb": lambda a: crow.cif_cb(3.0, alpha_ci=a),
        "CrowAMSAA.param_cb": lambda a: crow.param_cb("beta", alpha_ci=a),
        "mcf_cb": lambda a: mcf.mcf_cb([3.0], alpha_ci=a),
        "regression.cif_cb": lambda a: regression.cif_cb(
            [3.0], row, alpha_ci=a
        ),
        "copula.cb": lambda a: copula.cb(point, alpha_ci=a),
    }


@pytest.mark.parametrize(
    "name",
    [
        "CrowAMSAA.cif_cb",
        "CrowAMSAA.param_cb",
        "mcf_cb",
        "regression.cif_cb",
        "copula.cb",
    ],
)
def test_2043_a_level_above_one_half_warns_in_every_family(name):
    # The recurrent models, and cb of a copula of three or more series,
    # gave the 5% interval for alpha_ci=0.95 with no word.
    import warnings

    bound = _recurrent_and_copula_bounds()[name]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bound(0.95)
    level = [w for w in caught if "significance level" in str(w.message)]
    assert len(level) == 1 and level[0].filename == __file__
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bound(0.5)
    assert not [w for w in caught if "significance level" in str(w.message)]


#: The public methods whose ``alpha_ci`` is no interval's: a test's own
#: level, or a fit's target or warning called by the package alone.
_NO_INTERVAL = {
    "trend_test",
    "repair_test",
    "diagnose",
    "rejected",
    "oc_curve",
    "demonstration_probability",
    "mle_interval",
    "_BandWarnings.give",
    "RefitBounds.interval",
    "_Region.bounds",  # (ServiceAgeingModel.cb and param_cb check it)
    "ConfidenceBounds.wrap",
    "MixtureModel.plot",
}


def test_2043_every_public_method_checks_the_level_itself():
    # check_alpha_ci warns only in the method the user calls, so one that
    # leaves the check to a helper, or to the method it calls on some of its
    # ways out, says nothing there: it comes before anything can return.
    import ast
    import pathlib

    def returns(statement):
        return any(
            isinstance(node, ast.Return) for node in ast.walk(statement)
        )

    def checks(statement):
        if isinstance(statement, ast.If):  # (plot's None: no band)
            return ast.unparse(statement.test) == "alpha_ci is not None" and (
                checks(statement.body[0])
            )
        return (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and getattr(statement.value.func, "id", None) == "check_alpha_ci"
        )

    package = pathlib.Path(sp.__file__).parent
    seen, missing = 0, []
    for path in sorted(package.rglob("*.py")):
        if "tests" in path.relative_to(package).parts:
            continue
        for owner in ast.parse(path.read_text()).body:
            if not isinstance(owner, ast.ClassDef):
                continue
            for f in owner.body:
                if not isinstance(f, ast.FunctionDef):
                    continue
                name = f"{owner.name}.{f.name}"
                names = [a.arg for a in f.args.args + f.args.kwonlyargs]
                # One that passes its keywords on to a bound or a plot takes
                # an alpha_ci among them (a refusal does not use them)
                passed_on = (
                    f.args.kwarg is not None
                    and (f.name.endswith("cb") or "plot" in f.name)
                    and any(
                        isinstance(x, ast.Name) and x.id == f.args.kwarg.arg
                        for x in ast.walk(f)
                    )
                )
                if f.name.startswith("_") or not (
                    "alpha_ci" in names or passed_on
                ):
                    continue
                if {f.name, name} & _NO_INTERVAL:
                    continue
                seen += 1
                ways_out = [k for k, x in enumerate(f.body) if returns(x)]
                first = min(ways_out, default=len(f.body))
                if not any(checks(x) for x in f.body[:first]):
                    missing.append(name)
    assert seen > 250 and missing == []


@pytest.mark.parametrize(
    "ask",
    [
        lambda m, a: m["cure"].param_cb("alpha", alpha_ci=a),
        lambda m, a: m["states"].cb([2.0], "ill", alpha_ci=a),
        lambda m, a: m["additive"].summary(alpha_ci=a),
        lambda m, a: m["curve"].median_cb(alpha_ci=a),
        lambda m, a: m["curve"].get_plot_data(alpha_ci=a),
        lambda m, a: m["regression"].at([[0.0]]).cb(3.0, alpha_ci=a),
        lambda m, a: m["regression"].at([[0.0]]).quantile_cb(0.5, alpha_ci=a),
    ],
    ids=[
        "MixtureCure.param_cb",
        "MultiState.cb",
        "summary",
        "median_cb",
        "get_plot_data",
        "at.cb",
        "at.quantile_cb",
    ],
)
def test_2043_a_level_above_one_half_warns_once_in_the_others(
    ask, others_at_a_level
):
    import warnings

    for level, times in ((0.95, 1), (0.5, 0)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ask(others_at_a_level, level)
        said = [w for w in caught if "significance level" in str(w.message)]
        assert len(said) == times
        assert all(w.filename == __file__ for w in said)


@pytest.fixture(scope="module")
def others_at_a_level():
    names = ("WeibullMixtureCure", "ParametricMultiState", "AdditiveHazards")
    cure, states, additive = (fitted(CASE_BY_NAME[n]) for n in names)
    curve = sp.KaplanMeier.fit([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    return {
        "cure": cure,
        "states": states,
        "additive": additive,
        "curve": curve,
        "regression": sp.WeibullPH.fit(
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            Z=[[0.0], [1.0], [0.0], [1.0], [1.0], [0.0], [1.0], [0.0]],
        ),
    }
