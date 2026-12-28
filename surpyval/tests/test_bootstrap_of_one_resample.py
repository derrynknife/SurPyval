"""A bootstrap whose kept refits are all of one and the same resample has no
spread to read: its bounds are ``nan``, with a warning that says so, and not
of no width (#2505). It is told by the units drawn: refits of resamples that
differ can rightly agree."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval._bootstrap import (
    Resampling,
    Simulation,
    bootstrap_draws,
    percentile_interval,
)
from surpyval.multivariate import Clayton, Frank
from surpyval.utils.no_maximum import BootstrapRefitWarning

#: Of the resamples of two ages only the draw of both can be fitted
TWO = [87.93, 69.09]
HOW = {"n_boot": 40, "random_state": 1}


def _said(call, *args, **how):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call(*args, **how)
    return np.asarray(out, dtype=float), [w.message for w in caught]


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
@pytest.mark.parametrize(
    "bound, at",
    [
        ("param_cb", ["beta"]),
        ("cb", [[50.0, 80.0]]),
        ("quantile_cb", [0.1]),
        ("mean_cb", []),
    ],
)
def test_two_ages_have_no_bootstrap_bounds(bound, at, method):
    # They were [9.9504, 9.9504] for beta
    model = sp.Weibull.fit(TWO)
    # (and again, from the refits that are kept)
    for _ in range(2):
        cb, said = _said(getattr(model, bound), *at, method=method, **HOW)
        assert np.isnan(cb).all()
        assert len(said) == 1 and isinstance(said[0], BootstrapRefitWarning)
        text = str(said[0])
        assert "the bounds are nan" in text
        assert "refits that could be used are of one and the same" in text
        assert "Use method='lr', which needs no refits." in text
        assert "rough" not in text


def test_a_bound_that_weights_do_not_have_is_not_named():
    # (nor have two units a Wald bound with weights, #2500)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(TWO, w=[1.0, 2.0])
    cb, said = _said(model.param_cb, "beta", method="bootstrap", **HOW)
    assert np.isnan(cb).all()
    assert len(said) == 1 and "one and the same" in str(said[0])
    assert "method='lr'" not in str(said[0])


def test_the_public_refits_are_one():
    model = sp.Weibull.fit(TWO)
    with pytest.warns(BootstrapRefitWarning, match="one and the same") as w:
        boot = model.bootstrap(**HOW)
    assert len(boot) == 1 and len(w) == 1


@pytest.mark.parametrize(
    "data",
    [{"x": TWO, "n": [5, 5]}, {"x": [*TWO, 50.0]}],
    ids=["counts", "three ages"],
)
def test_resamples_that_differ_keep_their_bounds(data):
    model = sp.Weibull.fit(**data)
    cb, said = _said(model.param_cb, "beta", method="bootstrap", **HOW)
    assert cb[0] < cb[1]
    assert not any("one and the same" in str(w) for w in said)


def test_a_value_that_is_the_same_in_every_refit_keeps_its_bound():
    x = [12.0, 25, 31, 40, 48, 60, 66, 75, 90, 110]
    model = sp.Weibull.fit(x)
    cb, _ = _said(model.cb, [0.0, 50.0], method="bootstrap", **HOW)
    assert cb[0].tolist() == [1.0, 1.0] and cb[1, 0] < cb[1, 1]
    held = sp.Weibull.fit(TWO, fixed={"alpha": 80.0})
    cb, _ = _said(held.param_cb, "alpha", method="bootstrap", **HOW)
    assert cb.tolist() == [80.0, 80.0]


def test_it_is_told_by_the_units_and_not_by_the_refits():
    # Every refit is 7, of resamples that differ
    rs = Resampling([1, 1, 1], lambda r: 7.0)
    fits = bootstrap_draws(rs, float, 20, 1)
    assert fits.of_one == 0 and len(fits.fits) == 20
    assert percentile_interval(fits.values, 0.05).tolist() == [7.0, 7.0]
    # As are those of simulated data, which are drawn from the model
    fits = bootstrap_draws(Simulation(lambda rng: 0, float), float, 20, 1)
    assert fits.of_one == 0 and len(fits.fits) == 20

    # The draw of both units, in either order, is one resample
    def both(r):
        if r.counts.min() == 0:
            raise ValueError("one unit twice")
        return 7.0

    fits = bootstrap_draws(Resampling([1, 1], both), float, 20, 1)
    assert fits.of_one == 20 - fits.failed > 1
    assert fits.values.tolist() == [7.0] and fits.index.size == 1
    cb, said = _said(fits.warn, likelihood=False)
    assert said[0].failed == fits.failed and said[0].n_boot == 20


def test_a_single_unit_has_one_resample():
    curve = sp.KaplanMeier.fit([5.0])
    cb, said = _said(curve.quantile_cb, 0.5, method="bootstrap", **HOW)
    assert np.isnan(cb).all()
    assert "every resample drew the same units" in str(said[0])
    assert "More units would give" in str(said[0])


def test_units_that_are_all_alike():
    # Every resample is the data: a rate has no bound, and a probability at
    # the end of its range is given as the point it is, with its own warning
    model = sp.Exponential.fit([5.0, 5.0, 5.0])
    cb, said = _said(
        model.param_cb, model.parameter_names[0], method="bootstrap", **HOW
    )
    assert np.isnan(cb).all() and "one and the same" in str(said[0])
    for model in (sp.Bernoulli.fit([1] * 10), sp.Geometric.fit([1] * 10)):
        cb, said = _said(model.param_cb, "p", method="bootstrap", **HOW)
        assert cb.tolist() == [1.0, 1.0]
        assert not any("one and the same" in str(w) for w in said)


def test_a_single_refit_has_no_spread():
    # (of 2 resamples one is the same age twice)
    model = sp.BuckleyJames.fit(TWO, [[0.0], [1.0]])
    cb, said = _said(
        model.param_cb, "coef_0", method="bootstrap", n_boot=2, random_state=2
    )
    assert np.isnan(cb).all() and len(said) == 1
    text = str(said[0])
    assert "the bounds are nan: the one refit that could be used has" in text
    assert "(the other resample could not be fitted and was left" in text


def test_what_other_refits_have_to_say_is_not_held_back():
    # The words that this warning stands in for are said of the next model
    x = [[12.0, 31.0], [25.0, 35.0], [25.0, 18.0], [25.0, 22.0], [25.0, 40.0]]
    copula = Frank.fit(np.array(x), margins=[sp.Weibull, sp.Weibull])
    how = {"method": "bca", "n_boot": 10, "random_state": 1}
    one = sp.Weibull.fit(TWO)
    before = [str(w) for w in _said(copula.param_cb, "theta", **how)[1]]
    assert any("jackknife refits" in text for text in before)
    _said(one.param_cb, "beta", **how)
    after = [str(w) for w in _said(copula.param_cb, "theta", **how)[1]]
    assert after == before


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
@pytest.mark.parametrize(
    "on, sure", [("sf", 1.0), ("R", 1.0), ("ff", 0.0), ("Hf", 0.0)]
)
def test_what_is_certain_keeps_its_bound(on, sure, method):
    # Nothing has failed at age 0, whatever units are drawn
    model = sp.Weibull.fit(TWO)
    cb, said = _said(model.cb, [0.0, 50.0], on=on, method=method, **HOW)
    assert cb[0].tolist() == [sure, sure] and np.isnan(cb[1]).all()
    assert "nan but where the value is certain" in str(said[0])
    lower, _ = _said(
        model.cb, [0.0, 50.0], on=on, bound="lower", method=method, **HOW
    )
    assert lower[0] == sure and np.isnan(lower[1])


def test_regressions_before_the_first_failure():
    model = sp.BuckleyJames.fit(TWO, [[0.0], [1.0]])
    cb, _ = _said(model.cb, [10.0, 70.0], [0.0], method="bootstrap", **HOW)
    assert cb[0].tolist() == [1.0, 1.0]


def test_a_1_that_is_not_certain_has_no_bound():
    # A rate, a hazard, a cumulative hazard and a life that happen to be 1
    model = sp.Exponential.fit([1.0, 1.0, 1.0])
    name = model.parameter_names[0]
    how = {"method": "bootstrap", **HOW}
    assert model.params[0] == 1.0
    for call, at, more in (
        (model.param_cb, name, {}),
        (model.cb, 1.0, {"on": "hf"}),
        (model.cb, 1.0, {"on": "Hf"}),
        (model.mean_cb, None, {}),
    ):
        args = () if at is None else (at,)
        assert np.isnan(_said(call, *args, **more, **how)[0]).all()


def test_by_chance_a_larger_n_boot_is_named():
    model = sp.Weibull.fit(TWO)
    cb, said = _said(
        model.param_cb, "beta", method="bootstrap", n_boot=8, random_state=1
    )
    assert np.isnan(cb).all()
    assert "More units, or a larger n_boot, would give" in str(said[0])


@pytest.mark.parametrize("fitter", ["BuckleyJames", "RankAFT"])
def test_regressions_too(fitter):
    model = getattr(sp, fitter).fit(TWO, [[0.0], [1.0]])
    cb, said = _said(model.param_cb, "coef_0", method="bootstrap", **HOW)
    assert np.isnan(cb).all()
    assert len(said) == 1 and "one and the same resample" in str(said[0])


def test_and_those_that_count_their_refits_themselves():
    model = sp.QuantileRegression.fit(TWO, [[0.0], [1.0]])
    # (the unit without the covariate failed at 87.93)
    for call, at, bound in (
        (model.cb, 70.0, 1.0),
        (model.quantile_cb, 0.5, np.nan),
    ):
        for _ in range(2):
            cb, said = _said(call, at, [0.0], **HOW)
            np.testing.assert_array_equal(cb, [bound, bound])
            assert len(said) == 1
            assert "one and the same resample" in str(said[0])


@pytest.mark.parametrize("method", ["bootstrap", "bca"])
def test_copulas_too(method):
    # Neither pair drawn twice gives a margin
    x = [[12.0, 31.0], [25.0, 18.0]]
    model = Clayton.fit(x, margins=[sp.Weibull, sp.Weibull])
    cb, said = _said(model.cb, [[15.0, 20.0]], method=method, **HOW)
    assert np.isnan(cb).all()
    assert sum("one and the same resample" in str(w) for w in said) == 1
