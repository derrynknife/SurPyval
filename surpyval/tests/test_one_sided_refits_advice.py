"""The warning of a bootstrap bound whose refits all lie on one side of the
estimate names a bound that needs no refits only where the fit offers it
(#1949, principle 22).

``percentile_interval`` and ``bca_interval`` take the caller's alternative;
with none they name nothing in particular, never ``method='lr'``. A model
with no likelihood-ratio bound (Aalen's additive model) names what it has;
one that refuses it as a documented gap (``LR_GAP_ADDITIVE``) and the
composites built on one name no bound that needs no refits, the Wald bound
no more than their refusal of the likelihood ratio names it (#1929).

A fixture's bootstrap rarely puts every refit on one side, so the model
tests force it: ``one_sided`` moves every refit the check sees above the
estimate, and the warning the model's own call makes is read.
"""

import pickle
import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import _bootstrap
from surpyval._bootstrap import (
    NO_REFITS,
    bca_interval,
    offered_alternative,
    percentile_interval,
)
from surpyval.tests._helpers import fresh_conformance_fit, quietly

ONE_SIDED = "strictly on one side"
SIDES = ("lower", "upper")
ROW = np.array([[0.0, 1.8]])


def _one_sided_messages(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if ONE_SIDED in str(w.message)]


def _followed(call, **options):
    """What the forced warning of ``call(method=...)`` says to use, and
    the same call by each method it names: the advice followed. Every
    message of the call names the same ones, or none."""
    messages = _one_sided_messages(
        lambda: call(method="bootstrap", random_state=1, **options)
    )
    assert messages, "the forced one-sided warning was not given"
    named = {tuple(re.findall(r"method='(\w+)'", m)) for m in messages}
    assert len(named) == 1, named
    (kinds,) = named
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {kind: np.ravel(call(method=kind)) for kind in kinds}


@pytest.fixture
def one_sided(monkeypatch):
    """Every refit the one-sided check sees, moved above the estimate (the
    bound itself is computed from the refits as drawn)."""
    check = _bootstrap._warn_one_sided

    def forced(draws, estimate, *args, **kwargs):
        draws = np.asarray(draws, dtype=float)
        est = np.broadcast_to(
            np.asarray(estimate, dtype=float), draws.shape[1:]
        )
        above = np.where(np.isnan(draws), np.nan, est + 1.0)
        return check(above, estimate, *args, **kwargs)

    monkeypatch.setattr(_bootstrap, "_warn_one_sided", forced)


# -- the engine ---------------------------------------------------------------
def test_with_no_alternative_the_warning_names_no_method():
    draws = np.arange(1.0, 21.0)[:, None]
    messages = _one_sided_messages(
        lambda: percentile_interval(draws, 0.1, "two-sided", [0.0])
    )
    assert len(messages) == 1, messages
    assert "method=" not in messages[0], messages
    assert messages[0].endswith(f"Use {NO_REFITS}."), messages


def test_the_warning_names_the_callers_alternative():
    draws = np.arange(1.0, 21.0)[:, None]
    for call in (
        lambda: percentile_interval(
            draws, 0.1, "two-sided", [0.0], alternative="method='wald'"
        ),
        lambda: bca_interval(
            draws, [0.0], 0.0, 0.1, "two-sided", "method='wald'"
        ),
    ):
        messages = _one_sided_messages(call)
        assert len(messages) == 1, messages
        assert messages[0].endswith("Use method='wald'."), messages
        assert "method='lr'" not in messages[0], messages


def test_bca_with_no_alternative_names_no_method():
    draws = np.arange(1.0, 21.0)
    messages = _one_sided_messages(lambda: bca_interval(draws, 0.0, 0.0, 0.1))
    assert len(messages) == 1, messages
    assert "method=" not in messages[0], messages


def test_offered_alternative_names_what_the_check_accepts():
    def check(method):
        if method == "lr":
            raise ValueError("refused")

    assert offered_alternative(check) == "method='wald'"
    assert offered_alternative(lambda m: None) == (
        "method='lr' or method='wald'"
    )
    assert offered_alternative(check, ("lr",)) is None


def test_a_fractional_count_refusal_names_no_method():
    with pytest.raises(ValueError) as refusal:
        _bootstrap.Resampling([1.5, 2.0], lambda r: r)
    message = str(refusal.value)
    assert "'w'" in message and "method=" not in message, message


# -- a model with no likelihood-ratio bound -----------------------------------
def test_aalen_additive_names_wald_not_lr(one_sided):
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (60, 1))
    x = rng.exponential(1.0, 60) / (0.5 + Z[:, 0])
    c = (rng.uniform(0, 1, 60) < 0.2).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.AalenAdditive.fit(x, Z, c=c)
    messages = _one_sided_messages(
        lambda: model.cumulative_coefficients_cb(
            [0.5], method="bootstrap", n_boot=10, random_state=1
        )
    )
    assert messages, "the forced one-sided warning was not given"
    for m in messages:
        assert "method='lr'" not in m, m
        assert m.endswith("Use method='wald'."), m


# -- the additive hazards baselines whose likelihood ratio is refused ---------
@pytest.mark.parametrize("owner", ["GammaAH", "NormalAH"])
def test_a_refused_baseline_names_no_bound(owner, one_sided):
    model = fresh_conformance_fit(owner)
    messages = _one_sided_messages(
        lambda: model.cb(
            2.0, ROW, on="hf", method="bootstrap", n_boot=10, random_state=1
        )
    )
    assert messages, "the forced one-sided warning was not given"
    for m in messages:
        assert "method='lr'" not in m and "method='wald'" not in m, m
        assert m.endswith(f"Use {NO_REFITS}."), m


def test_a_refused_baselines_refits_warning_does_not_name_lr():
    # (on dev already: #1929; the check now reads the bound asked)
    model = fresh_conformance_fit("GammaAH")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(2.0, ROW, method="bootstrap", n_boot=10, random_state=1)
    assert not any("method='lr'" in str(w.message) for w in caught)


# -- a model whose likelihood-ratio bound works -------------------------------
@pytest.mark.parametrize("owner", ["WeibullPH", "WeibullAH"])
def test_a_model_with_the_likelihood_ratio_names_it(owner, one_sided):
    model = fresh_conformance_fit(owner)
    Z = np.zeros((1, np.shape(model.data.Z)[1]))
    messages = _one_sided_messages(
        lambda: model.cb(
            2.0, Z, on="hf", method="bootstrap", n_boot=10, random_state=1
        )
    )
    assert messages, "the forced one-sided warning was not given"
    assert all(m.endswith("Use method='lr'.") for m in messages), messages
    # and it runs on the same fit
    assert np.isfinite(quietly(model.cb, 2.0, Z, on="hf", method="lr")).all()


def test_a_weighted_regression_names_wald(one_sided):
    # A fit with weights refuses the likelihood ratio: its warnings name
    # the Wald bound (from the robust covariance), and the refits' warning
    # does not compare the bounds with method='lr'.
    rng = np.random.default_rng(1)
    Z = rng.uniform(0, 1, (40, 1))
    x = rng.weibull(1.5, 40) * 10 / (1 + Z[:, 0])
    w = rng.uniform(0.5, 2.0, 40)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullPH.fit(x, Z, w=w)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(
            2.0,
            [[0.5]],
            on="hf",
            method="bootstrap",
            n_boot=10,
            random_state=1,
        )
    messages = [str(w.message) for w in caught]
    sided = [m for m in messages if ONE_SIDED in m]
    assert sided and all(m.endswith("Use method='wald'.") for m in sided)
    assert not any("method='lr'" in m for m in messages), messages
    with pytest.raises(ValueError):
        model.cb(2.0, [[0.5]], method="lr")


# -- univariate fits ----------------------------------------------------------
def _univariate(dist=sp.Weibull, **options):
    rng = np.random.default_rng(3)
    x = 5.0 + 10.0 * rng.weibull(2.5, 30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return dist.fit(x, **options)


def _univariate_bounds(model, parameter):
    return {
        "cb": lambda **k: model.cb([12.0], **k),
        "quantile_cb": lambda **k: model.quantile_cb([0.3], **k),
        "mean_cb": lambda **k: model.mean_cb(**k),
        "rmst_cb": lambda **k: model.rmst_cb([12.0], **k),
        "mrl_cb": lambda **k: model.mrl_cb([12.0], **k),
        "cs_cb": lambda **k: model.cs_cb([3.0], 12.0, **k),
        "param_cb": lambda **k: model.param_cb(parameter, **k),
    }


@pytest.mark.parametrize("how", ["MPS", "MSE", "MOM"])
def test_a_fit_that_is_not_mle_names_no_bound(how, one_sided):
    # It has the bootstrap's bounds alone: the likelihood-ratio and Wald
    # bounds are refused ("Only MLE has confidence bounds").
    model = _univariate(how=how)
    for name, call in _univariate_bounds(model, "beta").items():
        assert _followed(call, n_boot=5) == {}, name
        for kind in ("lr", "wald"):
            with pytest.raises(ValueError):
                call(method=kind)


def test_a_probability_plotting_fit_names_the_pivotal_bound(one_sided):
    model = _univariate(how="MPP")
    calls = _univariate_bounds(model, "beta")
    for name in ("cb", "quantile_cb", "param_cb"):
        (bound,) = _followed(calls[name], n_boot=5).values()
        assert np.isfinite(bound).all(), name


@pytest.mark.parametrize(
    "dist, options, parameter, named",
    [
        (sp.Weibull, {}, "beta", {"wald"}),
        # no covariance, so no Wald bound
        (sp.Uniform, {}, "a", set()),
        # the robust covariance is not built for the offset
        (sp.Weibull, {"offset": True}, "gamma", set()),
        (sp.Weibull, {"offset": True}, "beta", {"wald"}),
    ],
    ids=["Weibull", "Uniform", "offset gamma", "offset beta"],
)
def test_a_weighted_fit_names_wald_where_it_has_it(
    dist, options, parameter, named, one_sided
):
    w = np.linspace(0.5, 2.0, 30)
    model = _univariate(dist, w=w, **options)
    call = _univariate_bounds(model, parameter)["param_cb"]
    followed = _followed(call, n_boot=5)
    assert set(followed) == named
    assert all(np.isfinite(bound).all() for bound in followed.values())
    with pytest.raises(ValueError):
        call(method="lr")


# -- frailty ------------------------------------------------------------------
def test_a_frailty_model_names_the_likelihood_ratio(one_sided):
    # Data with no frailty: theta is at its edge, 0, where the Wald bound
    # says nothing ([0, inf] or [0, 0]) and the likelihood ratio does.
    rng = np.random.default_rng(4)
    groups = np.repeat(np.arange(12), 4)
    x = 10.0 * rng.weibull(2.0, 48)
    for fitter in (sp.WeibullFrailty, sp.CoxFrailty):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(x, Z=(groups % 2)[:, None], groups=groups)
        followed = _followed(
            lambda **k: model.param_cb("theta", **k), n_boot=3
        )
        assert set(followed) == {"lr"}
        low, high = followed["lr"]
        assert low == 0.0 and 0.0 < high < 5.0, (fitter, followed)
        # A pickle drops the profile of a CoxFrailty's theta, and the
        # likelihood ratio refuses there: nothing is named. A coefficient's,
        # and a WeibullFrailty's, are searched from the data it keeps.
        restored = pickle.loads(pickle.dumps(model))
        for name in ("theta", model.parameter_names[-2]):
            followed = _followed(
                lambda **k: restored.param_cb(name, **k), n_boot=3
            )
            kept = fitter is sp.WeibullFrailty or name != "theta"
            assert set(followed) == ({"lr"} if kept else set()), name


# -- composites ---------------------------------------------------------------
@pytest.mark.parametrize("how", ["MLE", "MPP", "MPS"])
def test_a_competing_risks_model_names_what_it_takes(how, one_sided):
    # Fitted by MPP or MPS the model has neither a likelihood to profile
    # nor a covariance. A cause's own bound by MPP is pivotal, which the
    # model's cb does not take.
    rng = np.random.default_rng(0)
    t1, t2 = 10.0 * rng.weibull(1.5, 40), 12.0 * rng.weibull(1.5, 40)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.ParametricCompetingRisks.fit(
            np.minimum(t1, t2), np.where(t1 < t2, "a", "b"), how=how
        )
    for name, call, named in (
        ("cif", lambda **k: model.cb([4.0], "a", on="cif", **k), "lr wald"),
        ("all causes", lambda **k: model.cb([4.0], on="sf", **k), "lr wald"),
        ("one cause", lambda **k: model.cb([4.0], "a", on="sf", **k), "lr"),
        (
            "rmtl",
            lambda **k: [model.rmtl("a", 4.0, **k)[e] for e in SIDES],
            "lr wald",
        ),
    ):
        followed = _followed(call, n_boot=5)
        assert set(followed) == set(named.split() if how == "MLE" else [])
        for bound in followed.values():
            assert np.isfinite(bound).all(), (name, followed)


def test_an_aliased_andersen_gill_fit_names_no_bound(one_sided):
    # The robust Wald bound on cif is refused with an aliased column.
    rng = np.random.default_rng(5)
    n = 30
    i = np.repeat(np.arange(n), 3)
    x = np.cumsum(rng.exponential(1.0, (n, 3)), axis=1).ravel()
    c = np.tile([0, 0, 1], n)
    z = rng.normal(size=n)[i]
    for Z, named in ((z[:, None], {"wald"}), (np.c_[z, z], set())):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.AndersenGill.fit(x, Z, i, c=c)
        followed = _followed(
            lambda **k: model.cif_cb([1.0], np.zeros((1, Z.shape[1])), **k),
            n_boot=5,
        )
        assert set(followed) == named
        assert all(np.isfinite(bound).all() for bound in followed.values())


def _competing_risks(models):
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (60, 1))
    t1 = rng.weibull(1.5, 60) * 10 / (1 + Z[:, 0])
    t2 = rng.weibull(1.5, 60) * 12
    e = np.where(t1 < t2, "a", "b")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.ParametricCompetingRisksRegression.fit(
            np.minimum(t1, t2), Z, e, model=models
        )


def _cif(model):
    return lambda: model.cb(
        4.0,
        [[0.5]],
        "a",
        on="cif",
        method="bootstrap",
        n_boot=10,
        random_state=3,
    )


def test_a_mixed_competing_risks_regression_names_no_bound(one_sided):
    # One cause's model refuses the likelihood ratio: the cumulative
    # incidence reads both causes' models, so no bound is named.
    model = _competing_risks({"a": sp.WeibullPH, "b": sp.WeibullAH})
    messages = _one_sided_messages(_cif(model))
    assert messages, "the forced one-sided warning was not given"
    for m in messages:
        assert "method='lr'" not in m and "method='wald'" not in m, m


def test_a_competing_risks_regression_with_no_gap_names_both(one_sided):
    model = _competing_risks(sp.WeibullPH)
    messages = _one_sided_messages(_cif(model))
    assert messages, "the forced one-sided warning was not given"
    assert all(
        m.endswith("Use method='lr' or method='wald'.") for m in messages
    ), messages


def test_a_mixed_competing_risks_net_bound_names_its_causes_own(one_sided):
    # A cause's net function is its own model's bound: the WeibullPH
    # and the WeibullAH cause's likelihood-ratio bounds are offered, and
    # named; the GammaAH cause's is not.
    model = _competing_risks({"a": sp.WeibullPH, "b": sp.WeibullAH})
    other = _competing_risks({"a": sp.WeibullPH, "b": sp.GammaAH})
    for model, event, named in (
        (model, "a", True),
        (model, "b", True),
        (other, "b", False),
    ):
        messages = _one_sided_messages(
            lambda: model.cb(
                4.0,
                [[0.5]],
                event,
                on="sf",
                method="bootstrap",
                n_boot=10,
                random_state=3,
            )
        )
        assert messages, "the forced one-sided warning was not given"
        for m in messages:
            assert ("method='lr'" in m) is named, (event, m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert np.isfinite(
            model.cb(4.0, [[0.5]], "a", on="sf", method="lr")
        ).all()
        with pytest.raises(ValueError):
            model.cb(4.0, [[0.5]], "b", on="sf", method="lr")


def test_a_multi_state_model_on_a_refused_baseline_names_no_bound(one_sided):
    from surpyval.datasets import load_mgus2
    from surpyval.multistate import (
        ParametricMultiStateRegression,
        TransitionMatrix,
    )
    from surpyval.multistate._bounds import no_refits_alternative

    df = load_mgus2(spells=True).iloc[:400]
    tm = TransitionMatrix.illness_death(("mgus", "pcm", "death"))

    def fit(model):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return ParametricMultiStateRegression.fit(
                df["x"],
                df[["male"]],
                df["e"],
                df["state"],
                tl=df["tl"],
                i=df["id"],
                transitions=tm,
                model=model,
            )

    mixed = fit(
        {
            ("mgus", "pcm"): sp.WeibullAH,
            ("mgus", "death"): sp.WeibullPH,
            ("pcm", "death"): sp.WeibullPH,
        }
    )
    assert no_refits_alternative(mixed) is None
    messages = _one_sided_messages(
        lambda: mixed.cb(
            100.0,
            [[0.0]],
            "pcm",
            method="bootstrap",
            n_boot=5,
            random_state=1,
        )
    )
    assert messages, "the forced one-sided warning was not given"
    for m in messages:
        assert "method='lr'" not in m and "method='wald'" not in m, m
    plain = fit(sp.WeibullPH)
    assert no_refits_alternative(plain) == "method='lr' or method='wald'"
