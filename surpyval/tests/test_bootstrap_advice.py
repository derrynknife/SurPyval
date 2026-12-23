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


def _said(call):
    """The texts ``call()`` warns with."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught]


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
    (text,) = _said(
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
    (text,) = _said(
        lambda: percentile_interval(
            draws[:, :2], 0.05, "two-sided", np.zeros(2), **ask
        )
    )
    assert (
        "In 2 of 2 values, every one of the 5 to 7 bootstrap refits with a "
        "value (1 to 3 of the 8 had none and were left out)" in text
    )
    # a value none of whose refits is left out: the text it had
    (text,) = _said(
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
        (text,) = _said(call)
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
    assert model.maximum == "verified"
    said = _said(
        lambda: model.cb([12.0], method="bootstrap", n_boot=8, random_state=1)
    )
    (text,) = [t for t in said if _is_offset_text(t)]
    assert (
        "or use method='lr' (on some fits with an estimated offset it is "
        "nan, with a warning)." in text
    )
    assert np.isnan(_quiet(model.cb, [12.0], method="lr")).all()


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
