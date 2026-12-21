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
from surpyval.tests._helpers import fresh_conformance_fit

ONE_SIDED = "strictly on one side"
ROW = np.array([[0.0, 1.8]])


def _one_sided_messages(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught if ONE_SIDED in str(w.message)]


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
@pytest.mark.parametrize("owner", ["WeibullAH", "NormalAH"])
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
    model = fresh_conformance_fit("WeibullAH")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.cb(2.0, ROW, method="bootstrap", n_boot=10, random_state=1)
    assert not any("method='lr'" in str(w.message) for w in caught)


# -- a model whose likelihood-ratio bound works -------------------------------
def test_a_model_with_the_likelihood_ratio_names_it(one_sided):
    model = fresh_conformance_fit("WeibullPH")
    Z = np.zeros((1, np.shape(model.data.Z)[1]))
    messages = _one_sided_messages(
        lambda: model.cb(
            2.0, Z, on="hf", method="bootstrap", n_boot=10, random_state=1
        )
    )
    assert messages, "the forced one-sided warning was not given"
    assert all(m.endswith("Use method='lr'.") for m in messages), messages
    # and it runs on the same fit
    assert np.isfinite(model.cb(2.0, Z, on="hf", method="lr")).all()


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


# -- composites ---------------------------------------------------------------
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
    # cause's likelihood-ratio bound is offered, and named; the WeibullAH
    # cause's is not.
    model = _competing_risks({"a": sp.WeibullPH, "b": sp.WeibullAH})
    for event, named in (("a", True), ("b", False)):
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
