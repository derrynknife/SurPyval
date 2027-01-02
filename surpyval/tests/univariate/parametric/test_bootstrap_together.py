"""The bootstrap of a Weibull or a Gumbel on failures and running units,
whose refits are worked out together (``_bootstrap._solved_together``):
the same draws, values, counts and warnings as from one fit after
another."""

import copy
import json
import pickle
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

import surpyval as sp
from surpyval import _bootstrap as shared
from surpyval.univariate.parametric import _bootstrap
from surpyval.utils.no_maximum import BootstrapRefitWarning

LAWS = ("Weibull", "Gumbel", "GumbelLEV")


def sample(law, n, share, seed):
    """Ages to one digit, so with ties, and some of the units running (for
    a GumbelLEV, found failed)."""
    rng = np.random.default_rng([2407, 8, seed])
    x = np.round(10.0 * rng.weibull(1.5, n), 1) + 0.1
    c = (rng.random(n) < share).astype(int)
    c[:2] = 0
    if law != "Weibull":
        x = np.log(x)
    return (-x, -c) if law == "GumbelLEV" else (x, c)


def heard(call):
    """What ``call`` gives, and what it warns of."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return out, [(w.category, str(w.message)) for w in caught]


def ways(model):
    """The bounds and the refits of a copy of ``model``."""
    model = copy.deepcopy(model)
    first, second = model.dist.parameter_names
    seed = {"n_boot": 60, "random_state": 5}
    boot, said = heard(lambda: model.bootstrap(**seed))
    counts = (boot.failed, boot.no_estimate, boot.no_maximum, boot.unverified)
    many = np.random.default_rng(6)
    return [
        (boot.params, said),
        (np.array([len(boot), *counts]), []),
        heard(lambda: model.cb([2.0, 5.0], method="bootstrap", **seed)),
        heard(lambda: model.param_cb(second, method="bca", **seed)),
        heard(lambda: model.param_cb(first, method="bootstrap", **seed)),
        heard(
            lambda: model.quantile_cb(
                0.1, method="bootstrap", n_boot=40, random_state=many
            )
        ),
        (many.random(3), []),
    ]


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize(
    "n, share", [(20, 0.0), (20, 0.5), (4, 0.3)], ids=["all", "half", "few"]
)
def test_the_same_as_one_fit_after_another(law, n, share, monkeypatch):
    x, c = sample(law, n, share, n)
    model = getattr(sp, law).fit(x, c=c)
    together = ways(model)
    monkeypatch.setattr(_bootstrap, "_solved_together", lambda *_: None)
    for (one, said), (other, also) in zip(ways(model), together):
        np.testing.assert_allclose(other, one, rtol=1e-10, atol=1e-10)
        assert also == said


def test_resamples_without_a_best_answer_are_left_out(monkeypatch):
    """Of two units half the resamples hold one unit twice, and have none.
    The others are all the data themselves, and count as one."""
    model = sp.Weibull.fit([3.0, 5.0])
    together = ways(model)
    kept, failed, no_estimate = together[1][0][:3]
    assert no_estimate == failed > 10 and kept == 1
    category, message = together[0][1][0]
    assert category is BootstrapRefitWarning
    assert str(int(no_estimate)) in message
    monkeypatch.setattr(_bootstrap, "_solved_together", lambda *_: None)
    for (one, said), (other, also) in zip(ways(model), together):
        np.testing.assert_allclose(other, one, rtol=1e-10, atol=1e-10)
        assert also == said


def test_the_models_are_fitted_when_they_are_asked_for(monkeypatch):
    model = sp.Weibull.fit(*sample("Weibull", 20, 0.3, 1))
    fitted = []
    real = type(model.dist)._fit_from_surpyval_data

    def counted(self, *args, **kwargs):
        fitted.append(1)
        return real(self, *args, **kwargs)

    monkeypatch.setattr(type(model.dist), "_fit_from_surpyval_data", counted)
    boot = model.bootstrap(30, random_state=1)
    model.cb(5.0, method="bootstrap", n_boot=30, random_state=1)
    model.mean_cb(method="bca", n_boot=30, random_state=1)
    assert len(boot) == 30 and "kept=30" in repr(boot) and not fitted
    refit = boot.models[3]
    assert len(fitted) == len(boot.models) == 30
    # A list as any other, made once
    assert type(boot.models) is list and boot.models[3] is refit
    boot.models.append(refit)
    assert len(boot.models) == 31 and len(fitted) == 30
    # Each a whole model, of its own resample
    np.testing.assert_array_equal(
        [m.params for m in boot.models[:30]], boot.params
    )
    assert refit.maximum == "verified" and refit.data["n"].sum() == 20
    assert np.isfinite(refit.standard_errors()).all()
    assert refit.cb(5.0).shape[-1] == 2
    # (what is not there is said so)
    with pytest.raises(AttributeError, match="no attribute 'model'"):
        boot.model


def test_an_interrupted_first_look_is_followed_by_a_whole_one(monkeypatch):
    model = sp.Weibull.fit(*sample("Weibull", 20, 0.3, 1))
    boot = model.bootstrap(12, random_state=1)
    real, looks = _bootstrap._Solved.model, []

    def fifth(self):
        looks.append(1)
        if len(looks) == 5:
            raise KeyboardInterrupt
        return real.fget(self)

    monkeypatch.setattr(_bootstrap._Solved, "model", property(fifth))
    with pytest.raises(KeyboardInterrupt):
        boot.models
    assert len(boot.models) == 12


def test_threads_that_look_at_once_get_one_list():
    model = sp.Weibull.fit(*sample("Weibull", 20, 0.3, 1))
    for seed in range(5):
        boot = model.bootstrap(12, random_state=seed)
        start = threading.Barrier(6)

        def look(_):
            start.wait()
            return boot.models

        with ThreadPoolExecutor(6) as pool:
            found = list(pool.map(look, range(6)))
        assert len(found[0]) == 12
        assert all(one is found[0] for one in found)


def test_they_can_be_pickled_and_written():
    model = sp.Weibull.fit(*sample("Weibull", 20, 0.3, 2))
    boot = model.bootstrap(10, random_state=1)
    again = pickle.loads(pickle.dumps(boot))
    np.testing.assert_array_equal(again.models[2].params, boot.params[2])
    np.testing.assert_array_equal(
        json.loads(json.dumps(boot.to_dict()))["params"], boot.params
    )
    # (and the model, with the refits it keeps)
    assert pickle.loads(pickle.dumps(model)).params.tolist() == list(
        model.params
    )


@pytest.mark.parametrize("numbers", [1, 50, 1_000_000])
def test_how_many_at_a_time_does_not_matter(numbers, monkeypatch):
    model = sp.Weibull.fit(*sample("Weibull", 20, 0.3, 3))
    monkeypatch.setattr(shared, "_TOGETHER", numbers)
    boot = copy.deepcopy(model).bootstrap(25, random_state=1)
    monkeypatch.setattr(_bootstrap, "_solved_together", lambda *_: None)
    one = copy.deepcopy(model).bootstrap(25, random_state=1)
    np.testing.assert_allclose(boot.params, one.params, rtol=1e-12)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "options",
    [
        {"w": np.linspace(0.5, 1.5, 20)},
        {"w": np.full(20, 2.0)},
        {"fixed": {"beta": 1.5}},
        {"how": "MPS"},
        {"lfp": True},
        {"offset": True},
        {"hr": 2.0},
        {"solve": True, "c": np.repeat([0, -1], [16, 4])},
    ],
    ids=lambda options: next(iter(options)),
)
def test_other_fits_are_refitted_one_by_one(options):
    x, _ = sample("Weibull", 20, 0.0, 4)
    model = sp.Weibull.fit(x, **options)
    rows = _bootstrap._rows(model)
    assert _bootstrap._solved_together(model, rows, None) is None
    boot = model.bootstrap(3, random_state=1)
    assert len(boot.models) == len(boot)


@pytest.mark.parametrize("law", [*LAWS, "Gompertz"])
def test_late_entry_too(law, monkeypatch):
    """Some entered late, or all, where some resamples have no best answer."""
    for every in (False, True):
        x, c = sample("Weibull", 15, 0.4, 6)
        entry = x * np.random.default_rng([2407, 14]).random(15)
        if not every:
            entry[::2] = 0.0
        rows = {"x": x, "c": c, "tl": entry}
        if law in ("Gumbel", "GumbelLEV"):
            with np.errstate(divide="ignore"):
                rows = {"x": np.log(x), "c": c, "tl": np.log(entry)}
        if law == "GumbelLEV":
            rows = {"x": -rows["x"], "c": -c, "tr": -rows["tl"]}
        model = getattr(sp, law).fit(**rows)
        assert model.optimizer == "direct"
        together = ways(model)
        with monkeypatch.context() as patch:
            patch.setattr(_bootstrap, "_solved_together", lambda *_: None)
            for (one, said), (other, also) in zip(ways(model), together):
                np.testing.assert_allclose(other, one, rtol=1e-9, atol=1e-9)
                assert also == said


def test_a_fit_by_another_method_is_refitted_by_it():
    """However it says that it was found."""
    x, _ = sample("Weibull", 20, 0.0, 4)
    model = sp.Weibull.fit(x, how="MPS")
    by_spacings = copy.deepcopy(model).bootstrap(5, random_state=1)
    model.optimizer = "direct"
    boot = model.bootstrap(5, random_state=1)
    assert {m.method for m in boot.models} == {"MPS"}
    np.testing.assert_array_equal(boot.params, by_spacings.params)
    likely = sp.Weibull.fit(x).bootstrap(5, random_state=1)
    assert np.all(np.abs(boot.params - likely.params) > 1e-6)


def test_a_unit_running_at_age_0_is_no_hindrance(monkeypatch):
    x, c = sample("Weibull", 20, 0.3, 5)
    model = sp.Weibull.fit(np.r_[0.0, x], c=np.r_[1, c])
    boot = copy.deepcopy(model).bootstrap(25, random_state=1)
    monkeypatch.setattr(_bootstrap, "_solved_together", lambda *_: None)
    one = copy.deepcopy(model).bootstrap(25, random_state=1)
    np.testing.assert_allclose(boot.params, one.params, rtol=1e-12)


@pytest.mark.parametrize("law", [*LAWS, "Gompertz"])
@pytest.mark.parametrize("off", [0.0, 1e-15])
def test_a_resample_that_is_the_data_gives_the_fit(law, off, monkeypatch):
    """To the last digit, though the solver be off by one: with 3 or 4 units
    a tenth of the resamples or more are the data, and the BCa bounds count
    those that are level with the fit."""
    real = _bootstrap.solve_many
    monkeypatch.setattr(
        _bootstrap, "solve_many", lambda *a: real(*a) * (1.0 + off)
    )
    for seed in range(4):
        x, c = sample(
            "Weibull" if law == "Gompertz" else law, 3 + seed % 2, 0.3, seed
        )
        model = getattr(sp, law).fit(x, c=c)
        assert model.optimizer == "direct"
        kept = copy.deepcopy(model)
        boot = kept.bootstrap(200, random_state=7)
        level = np.all(boot.params == model.params, axis=1)
        assert level.sum() >= 10
        first, _ = model.dist.parameter_names
        ask = {"method": "bca", "n_boot": 200, "random_state": 7}
        together = [kept.param_cb(first, **ask), kept.cb(x, **ask)]
        alone = copy.deepcopy(model)
        with monkeypatch.context() as patch:
            patch.setattr(_bootstrap, "_solved_together", lambda *_: None)
            one = alone.bootstrap(200, random_state=7)
            np.testing.assert_array_equal(
                level, np.all(one.params == model.params, axis=1)
            )
            each = [alone.param_cb(first, **ask), alone.cb(x, **ask)]
        for ours, theirs in zip(together, each):
            np.testing.assert_allclose(ours, theirs, rtol=1e-9, atol=1e-9)


def test_with_many_rows_they_are_refitted_one_by_one(monkeypatch):
    """Where that takes no longer: sooner with a late entry."""
    x, c = sample("Weibull", 20, 0.3, 5)
    plain = sp.Weibull.fit(x, c=c)
    late = sp.Weibull.fit(x, c=c, tl=0.5 * x)

    def together(model):
        rows = _bootstrap._rows(model)
        return _bootstrap._solved_together(model, rows, None) is not None

    rows = len(plain.data["x"])
    monkeypatch.setattr(_bootstrap, "_MOST_ROWS", (rows, rows - 1))
    assert together(plain) and not together(late)
    monkeypatch.setattr(_bootstrap, "_MOST_ROWS", (rows - 1, 100))
    assert not together(plain) and together(late)
