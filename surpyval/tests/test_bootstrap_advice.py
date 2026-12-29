"""What a bootstrap bound's warnings and refusals say of the fit they are
given on (#2010, principle 22): the count of the refits compared is right,
and every bound a text names is one the same call takes, and gives a number.

``test_one_sided_refits_advice.py`` has the one-sided warning's advice on the
models that offer it; the conformance suite's bootstrap property follows the
texts on every registered case, as fitted. Here are the fits the registry
does not have: weights, other fitting methods, an aliased column, no finite
maximum. A small bootstrap rarely sets these texts off, so the tests force
them, and read what the model's own call says.
"""

import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import _bootstrap
from surpyval._bootstrap import NO_REFITS, Refits, percentile_interval
from surpyval.univariate._refit_bounds import bca_bounds, warn_absent
from surpyval.utils.no_maximum import fit_anyway


def _said(call):
    """The texts ``call()`` warns with."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught]


def _one_sided(call):
    """The one-sided warnings of ``call()`` (so few refits have others)."""
    return [t for t in _said(call) if "on one side of the estimate" in t]


def _quiet(call, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def _follow(call, text):
    """The bounds ``text`` names, each asked for by the same ``call``."""
    named = set(re.findall(r"method='(\w+)'", text))
    return {how: np.ravel(_quiet(call, method=how)) for how in named}


# -- the refits the one-sided warning counts ----------------------------------
def test_one_sided_warning_counts_the_refits_compared():
    # the reproducer of #2010: 3 of the 4 refits have a value
    draws = np.array([[1.0], [2.0], [3.0], [np.nan]])
    (text,) = _one_sided(
        lambda: percentile_interval(
            draws, 0.05, "two-sided", np.array([0.5]), nan_skip=True
        )
    )
    assert (
        "every one of the 3 bootstrap refits with a value (1 of the 4 had "
        "none and was left out) is strictly on one side" in text
    )
    assert "extreme order statistic, or the refits left out)" in text


def test_one_sided_warning_counts_over_several_values():
    draws = np.arange(1.0, 25.0).reshape(8, 3)
    draws[0, 0] = draws[:3, 1] = np.nan
    ask = dict(nan_skip=True)
    (text,) = _one_sided(
        lambda: percentile_interval(
            draws[:, :2], 0.05, "two-sided", np.zeros(2), **ask
        )
    )
    assert (
        "In 2 of 2 values, every one of the 5 to 7 bootstrap refits with a "
        "value (1 to 3 of the 8 had none and were left out)" in text
    )
    # a value none of whose refits is left out: the text it had
    (text,) = _one_sided(
        lambda: percentile_interval(
            draws[:, 2:], 0.05, "two-sided", np.zeros(1), **ask
        )
    )
    assert "every one of the 8 bootstrap refits is strictly" in text
    assert "left out" not in text


def test_one_sided_warning_counts_what_the_caller_left_out():
    # BCa reads each value from the refits that have it, and a parameter's
    # bound is given those alone
    draws = np.array([1.0, 2.0, 3.0, np.nan])[:, None]
    jack = np.arange(4.0)[:, None]
    for call in (
        lambda: bca_bounds(draws, [0.5], jack, np.ones(4), 0.05, "two-sided"),
        lambda: percentile_interval(
            draws[:3], 0.05, "two-sided", [0.5], left_out=1
        ),
    ):
        (text,) = _one_sided(call)
        assert "every one of the 3 bootstrap refits with a value" in text
        assert "(1 of the 4 had none and was left out)" in text


# -- a covariate level some refits lack ---------------------------------------
def test_warn_absent_names_the_callers_bounds():
    for alternative, end in (
        ("method='lr'", "use method='lr', which needs no refits."),
        (
            "method='lr' or method='wald'",
            "use method='lr' or method='wald', which need no refits.",
        ),
        (None, f"use {NO_REFITS}."),
    ):
        (text,) = _said(lambda: warn_absent({"z": 2}, 9, alternative))
        assert "'z' in 2" in text and text.endswith(end), text


@pytest.mark.parametrize("runs_off", [False, True])
def test_a_panel_fit_is_told_of_a_bound_it_takes(runs_off, monkeypatch):
    # With the column cos(unit) the fit has no finite maximum, and refuses
    # the likelihood ratio (#1980).
    from surpyval.multistate import _panel_bounds
    from surpyval.tests.conformance.registry import CASES

    case = next(c for c in CASES if c.name == "PanelMultiStateRegression")
    data = case.data()
    if runs_off:
        cos = np.cos(np.asarray(data["i"], float))
        data = {**data, "Z": np.c_[np.asarray(data["Z"], float), cos]}
    model = _quiet(case.fit, data)
    assert (model.maximum == "no finite maximum") is runs_off
    name = model.covariate_names[0]
    monkeypatch.setattr(_panel_bounds, "_absent_names", lambda m, f: [name])
    parameter = next(p for p in model.parameter_names if p.endswith(name))

    def call(**kwargs):
        return model.param_cb(parameter, **kwargs)

    said = _said(lambda: call(method="bootstrap", n_boot=3, random_state=1))
    (text,) = [t for t in said if "no unit at the level" in t]
    followed = _follow(call, text)
    assert set(followed) == (set() if runs_off else {"lr", "wald"})
    # (the likelihood-ratio region of this small fixture has no end short of
    # infinity on a coefficient: a bound, as the data put it, and not nan)
    assert not any(np.isnan(bound).any() for bound in followed.values())
    if runs_off:
        with pytest.raises(ValueError, match="method='lr' is refused"):
            call(method="lr")


# -- a plain parametric fit ---------------------------------------------------
W = np.linspace(0.5, 2.0, 30)
FITS = [
    (sp.Weibull, {}, "lr"),
    (sp.Weibull, {"w": W}, "wald"),
    (sp.Weibull, {"how": "MPP"}, "pivotal"),
    (sp.Weibull, {"how": "MPS"}, None),
    (sp.Uniform, {}, "lr"),
    (sp.Uniform, {"w": W}, None),
    (sp.Uniform, {"how": "MPP"}, None),
    (sp.Weibull, {"offset": True}, "lr"),
    (sp.Weibull, {"offset": True, "w": W}, "wald"),
    (sp.Weibull, {"offset": True, "how": "MPP"}, None),
    (sp.Weibull, {"offset": True, "how": "MPS"}, None),
]


@pytest.fixture
def lacking(monkeypatch):
    """A quarter of the refits reported as failed, and ``missing(share)``
    the share of them with no value of any parameter."""
    warn = Refits.warn

    def forced(self, *args, **kwargs):
        few = self.n_boot // 4
        told = {**vars(self), "failed": few, "causes": {"forced": few}}
        return warn(Refits(**told), *args, **kwargs)

    monkeypatch.setattr(Refits, "warn", forced)

    def missing(share):
        from surpyval.univariate.parametric import _bootstrap as parametric

        draw = parametric.bootstrap_draws

        def drawn(*args):
            fits = draw(*args)
            fits.values[: int(share * len(fits.fits))] = np.nan
            return fits

        monkeypatch.setattr(parametric, "bootstrap_draws", drawn)

    return missing


def _fit(dist, options, shape=2.5):
    x = 5.0 + 10.0 * np.random.default_rng(3).weibull(shape, 30)
    return _quiet(dist.fit, x, **options)


def _is_offset_text(text):
    return "inconsistent at an offset" in text


@pytest.mark.parametrize("dist, options, named", FITS)
def test_a_parametric_fits_texts_name_what_it_takes(
    dist, options, named, lacking
):
    model = _fit(dist, options)
    parameter = model.dist.parameter_names[-1]
    calls = {
        "cb": lambda **k: model.cb([12.0], **k),
        "param": lambda **k: model.param_cb(parameter, **k),
    }
    if model.offset:
        calls["gamma"] = lambda **k: model.param_cb("gamma", **k)
    for share, about in ((0.25, "have no value of"), (0.75, "is refused")):
        lacking(share)
        for name, call in calls.items():
            model._bootstrap_refits = None
            said = _said(
                lambda: call(method="bootstrap", n_boot=8, random_state=1)
            )
            failed = [t for t in said if "raised forced" in t]
            texts = failed + [t for t in said if _is_offset_text(t)]
            assert len(texts) == 1 + bool(model.offset), said
            if name != "cb":
                lacks = [t for t in said if about in t]
                assert len(lacks) == 1, said
                texts += lacks
            # (the robust covariance is not built for the offset)
            none = named is None or (name == "gamma" and "w" in options)
            for text in texts:
                followed = _follow(call, text)
                assert set(followed) == (set() if none else {named}), text
                assert all(np.isfinite(b).all() for b in followed.values())


def test_an_offset_fit_is_told_the_likelihood_ratio_can_be_nan():
    # The region of this fit reaches the first failure, where the likelihood
    # is unbounded: its likelihood-ratio bound is nan, with a warning.
    x = 5.0 + 10.0 * np.random.default_rng(2).weibull(1.3, 30)
    model = _quiet(sp.Weibull.fit, x, offset=True)
    assert model.maximum == "local maximum"
    said = _said(
        lambda: model.cb([12.0], method="bootstrap", n_boot=8, random_state=1)
    )
    (text,) = [t for t in said if _is_offset_text(t)]
    assert (
        "or use method='lr' (on some fits with an estimated offset it is "
        "nan, with a warning)." in text
    )
    assert np.isnan(_quiet(model.cb, [12.0], method="lr")).all()


@fit_anyway()
def test_an_offset_fit_with_no_maximum_is_told_to_fix_the_offset():
    x = 5.0 + 10.0 * np.random.default_rng(0).weibull(1.3, 30)
    model = _quiet(sp.Weibull.fit, x, offset=True)
    assert model.maximum == "no finite maximum"
    said = _said(
        lambda: model.cb([12.0], method="bootstrap", n_boot=8, random_state=1)
    )
    (text,) = [t for t in said if _is_offset_text(t)]
    assert text.endswith("Fix the offset with fixed={'gamma': value}.")
    with pytest.raises(ValueError, match="unbounded"):
        model.cb([12.0], method="lr")


# -- an aliased column on a recurrent-event Cox model -------------------------
def _recurrent(aliased):
    rng = np.random.default_rng(5)
    n = 30
    i = np.repeat(np.arange(n), 3)
    x = np.cumsum(rng.exponential(1.0, (n, 3)), axis=1).ravel()
    c = np.tile([0, 0, 1], n)
    z = rng.normal(size=n)[i]
    e = np.where(c == 1, None, np.where(rng.random(x.size) < 0.5, "a", "b"))
    return x, np.c_[z, z] if aliased else z[:, None], i, c, e


@pytest.mark.parametrize("aliased", [False, True])
@pytest.mark.parametrize("fitter", ["AG", "PWP", "CSAG"])
def test_a_refused_curve_bound_names_what_the_fit_takes(
    fitter, aliased, monkeypatch
):
    from surpyval.recurrent import (
        AndersenGill,
        CauseSpecificAndersenGill,
        PrenticeWilliamsPeterson,
    )

    x, Z, i, c, e = _recurrent(aliased)
    row = np.zeros((1, Z.shape[1]))
    if fitter == "CSAG":
        model = _quiet(CauseSpecificAndersenGill.fit, x, Z, i=i, c=c, e=e)
        calls = [
            lambda **k: model.total_cif_cb([1.0], row, **k),
            lambda **k: model.cif_cb([1.0], row, "a", **k),
        ]
    else:
        cls = AndersenGill if fitter == "AG" else PrenticeWilliamsPeterson
        model = _quiet(cls.fit, x, Z, i=i, c=c)
        stratum = {} if fitter == "AG" else {"stratum": 1}
        calls = [lambda **k: model.cif_cb([1.0], row, **stratum, **k)]
    # every value refused, however few refits lack it
    monkeypatch.setattr(
        _bootstrap, "past_half", lambda m, kept: np.ones(np.shape(m), bool)
    )
    for call in calls:
        said = _said(
            lambda: call(method="bootstrap", n_boot=5, random_state=1)
        )
        (text,) = [t for t in said if "refused (nan)" in t]
        followed = _follow(call, text)
        assert set(followed) == (set() if aliased else {"wald"})
        assert all(np.isfinite(bound).all() for bound in followed.values())
        if aliased:
            assert "Use a fit without the aliased column(s) of Z" in text
            with pytest.raises(ValueError, match="Refit without"):
                call(method="wald")


@pytest.mark.parametrize("aliased", [False, True])
@pytest.mark.parametrize("fitter", ["AG", "PWP", "CSAG"])
def test_the_refits_warnings_name_what_a_recurrent_cox_fit_takes(
    fitter, aliased
):
    # A covariate one item alone has is missing from about 37% of the
    # refits, which are said to have no estimate of its coefficient; the
    # resamples that fail and those that enter late say the same.
    from surpyval.recurrent import (
        AndersenGill,
        CauseSpecificAndersenGill,
        PrenticeWilliamsPeterson,
    )

    x, Z, i, c, e = _recurrent(aliased)
    Z = np.c_[Z, i == 0]
    row = np.zeros((1, Z.shape[1]))
    row[0, -1] = 1.0
    if fitter == "CSAG":
        # (that item has no event of one type: refused otherwise)
        with fit_anyway():
            model = _quiet(CauseSpecificAndersenGill.fit, x, Z, i=i, c=c, e=e)

        def call(**k):
            return model.total_cif_cb([1.0], row, **k)

    else:
        cls = AndersenGill if fitter == "AG" else PrenticeWilliamsPeterson
        model = _quiet(cls.fit, x, Z, i=i, c=c)
        stratum = {} if fitter == "AG" else {"stratum": 1}

        def call(**k):
            return model.cif_cb([1.0], row, **stratum, **k)

    said = _said(lambda: call(method="bootstrap", n_boot=40, random_state=1))
    (text,) = [t for t in said if "could not estimate a coefficient" in t]
    followed = _follow(call, text)
    # (a type with no event of that item's has no finite maximum, and so no
    # Wald bound there: ``utils.wald_maximum``)
    lost = aliased or fitter == "CSAG"
    assert set(followed) == (set() if lost else {"wald"})
    assert all(np.isfinite(bound).all() for bound in followed.values())
    assert ("Use a fit without the aliased" in text.replace("use", "Use")) is (
        aliased
    )


def test_every_warning_of_a_curves_refits_names_the_callers_bound():
    from types import SimpleNamespace

    from surpyval._bootstrap import Resampling
    from surpyval.univariate.regression.proportional_hazards import (
        _cox_bootstrap as cox,
    )

    draws = iter(range(100))

    def refit(resample):
        k = next(draws)
        if k % 5 == 0:
            raise ValueError("forced")
        return SimpleNamespace(k=k)

    for alternative, use in (
        ("method='wald'", "use method='wald'."),
        (None, f"use {cox.WITHOUT_ALIASED}."),
    ):
        said = _said(
            lambda: cox.curve_draws(
                Resampling(np.ones(4), refit),
                np.array([1.0]),
                np.array([[True]]),
                "Hf",
                20,
                1,
                lambda fit: np.array([1.0]),
                lambda fit: np.array([fit.k % 5 == 1]),
                lambda fit: 2.0,
                first=lambda fit: (
                    0.0 if fit is None or fit.k % 5 != 2 else 1.5
                ),
                alternative=alternative,
            )
        )
        assert len(said) == 3
        assert all(text.endswith(use) for text in said), said


# -- the curve of an interval-censored or right-truncated Cox fit -------------
IC_X = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8]]
IC_X += [[5, 5], [7, 7], [1, 4], [2, 6], [5, 9]]
IC_C = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
IC_Z = [0] * 5 + [1] * 5


@pytest.mark.parametrize("data", ["interval", "truncated"])
def test_a_cox_npmle_curves_warning_names_what_it_takes(data):
    if data == "interval":
        model = _quiet(sp.CoxPH.fit, IC_X, IC_Z, c=IC_C)
    else:
        rng = np.random.default_rng(0)
        tr = rng.uniform(4.0, 8.0, 16)
        x = np.round(np.minimum(rng.uniform(0.5, 7.0, 16), 0.95 * tr), 2)
        model = _quiet(sp.CoxPH.fit, x, np.tile([0, 1], 8), tr=tr)
    boot = dict(method="bootstrap", n_boot=60, random_state=1)
    said = _said(lambda: model.cb([2.0, 4.0], [0], **boot))
    (text,) = [t for t in said if "no finite maximum" in t]
    assert "method=" not in text
    assert text.endswith("or use param_cb for the coefficients.")
    for how in ("lr", "profile"):
        with pytest.raises(ValueError, match="has no likelihood-ratio bound"):
            model.cb([2.0, 4.0], [0], method=how)
    assert np.isfinite(_quiet(model.param_cb, "coef_0")).all()
    # the coefficients' own warning keeps the bound they take
    if data == "interval":
        fresh = _quiet(sp.CoxPH.fit, IC_X, IC_Z, c=IC_C)
        said = _said(lambda: fresh.param_cb("coef_0", **boot))
        (text,) = [t for t in said if "no finite maximum" in t]
        followed = _follow(lambda **k: fresh.param_cb("coef_0", **k), text)
        assert set(followed) == {"profile"}
        assert np.isfinite(followed["profile"]).all()


# -- a Uniform ----------------------------------------------------------------
UNIFORM = np.arange(1.0, 13.0)
SHARED = {"cb", "Hf", "quantile", "mean", "param"}


@pytest.mark.parametrize("options, exact, other", [
    ({}, True, "lr"),
    ({"n": [2] + [1] * 11}, True, "lr"),
    # (no Wald bound: its ends are the first and the last failure, #2523)
    ({"w": np.linspace(0.5, 2.0, 12)}, False, None),
    ({"fixed": {"a": 0.0}}, False, "lr"),
    ({"how": "MPP"}, False, None),
    ({"how": "MPS"}, False, None),
])  # fmt: skip
def test_a_uniforms_warning_names_what_it_takes(options, exact, other):
    model = _quiet(sp.Uniform.fit, UNIFORM, **options)
    calls = {
        "cb": lambda **k: model.cb([5.0], **k),
        "Hf": lambda **k: model.cb([5.0], on="Hf", **k),
        "hf": lambda **k: model.cb([5.0], on="hf", **k),
        "df": lambda **k: model.cb([5.0], on="df", **k),
        "quantile": lambda **k: model.quantile_cb([0.3], **k),
        "mean": lambda **k: model.mean_cb(**k),
        "rmst": lambda **k: model.rmst_cb(6.0, **k),
        "cs": lambda **k: model.cs_cb(2.0, 3.0, **k),
        "mrl": lambda **k: model.mrl_cb(3.0, **k),
        "param": lambda **k: model.param_cb("b", **k),
    }
    for name, call in calls.items():
        for kind in ("bootstrap", "bca"):
            said = _said(lambda: call(method=kind, n_boot=8, random_state=1))
            (text,) = [t for t in said if "inconsistent at a Uniform" in t]
            followed = _follow(call, text.split("sample size. ")[1])
            named = {other} - {None}
            named |= {"exact"} if exact and name in SHARED else set()
            assert set(followed) == named, (name, text)
            # (an end of a fit with the other end fixed has no lower
            # likelihood-ratio bound past the data's own)
            assert all(np.isfinite(b).any() for b in followed.values())
            if not named and "how" in options:
                assert "refit by maximum likelihood (how='MLE')" in text
    if other is None:
        refit = _quiet(sp.Uniform.fit, UNIFORM)
        assert np.isfinite(_quiet(refit.cb, [5.0], method="lr")).all()


def test_a_censored_uniform_by_plotting_is_not_sent_to_a_fit_without_one():
    c = [0] * 9 + [1] * 3
    model = _quiet(sp.Uniform.fit, UNIFORM, c=c, how="MPP")
    said = _said(
        lambda: model.cb([5.0], method="bootstrap", n_boot=8, random_state=1)
    )
    (text,) = [t for t in said if "inconsistent at a Uniform" in t]
    assert text.endswith("This fit has no bound that needs no refits.")
    # (its maximum-likelihood fit has the estimates alone, #2524)
    fitted = sp.Uniform.fit(UNIFORM, c=c)
    with pytest.raises(ValueError, match="only the estimates are known"):
        fitted.cb([5.0], method="lr")
