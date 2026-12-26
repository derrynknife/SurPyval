"""The Wald bounds of a distribution's fit with no finite maximum
(``utils.wald_maximum``): ``nan``, with one warning, but for the few that do
not depend on where the search stopped."""

import copy
import functools
import warnings

import numpy as np
import pytest
from scipy.special import expit, logit
from scipy.stats import chi2, norm

import surpyval as sp
from surpyval.utils.no_maximum import fit_anyway
from surpyval.utils.wald_maximum import wald_as_computed

COUNTS = [3, 4, 4, 5, 5, 5, 6, 6, 7]
ZEROS, ABUT = 4, [[1, 3], [3, 5], [3, 5]]


def quietly(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with fit_anyway():
            return call()


@functools.cache
def fitted(which):
    model = quietly(
        {
            "to a Poisson": lambda: sp.NegativeBinomial.fit(COUNTS),
            "to 0": lambda: sp.Poisson.fit(np.zeros(30)),
            "zeros and a spike": lambda: sp.Weibull.fit(
                [0] * ZEROS + ABUT, zi=True
            ),
        }[which]
    )
    # (the best Poisson of 30 zeros is at the end of the range, mu = 0, where
    # there is no curvature either)
    at_an_end = which == "to 0"
    assert model.maximum == ("verified" if at_an_end else "no finite maximum")
    return model


def told(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.asarray(call(), dtype=float)
    return out, [str(w.message) for w in caught]


BOUNDS = {
    "param": lambda m, **kw: m.param_cb(m.parameter_names[0], **kw),
    "sf": lambda m, **kw: m.cb([1, 4], **kw),
    "hf": lambda m, **kw: m.cb([1, 4], on="hf", **kw),
    "upper": lambda m, **kw: m.cb([1, 4], bound="upper", **kw),
    "quantile": lambda m, **kw: m.quantile_cb([0.1, 0.5], **kw),
    "mean": lambda m, **kw: m.mean_cb(**kw),
    "mrl": lambda m, **kw: m.mrl_cb(1, **kw),
    "cs": lambda m, **kw: m.cs_cb(1, 2, **kw),
}


@pytest.mark.parametrize("which", ["to a Poisson", "to 0"])
@pytest.mark.parametrize("bound", BOUNDS)
def test_nan_with_one_warning(which, bound):
    model = fitted(which)
    found, said = told(lambda: BOUNDS[bound](model))
    with wald_as_computed():
        shape = np.shape(quietly(lambda: BOUNDS[bound](model)))
    assert found.shape == shape and np.isnan(found).all()
    assert len(said) == 1
    why = {"to 0": "at mu = 0, the end of its range"}
    assert why.get(which, "no finite maximum") in said[0]


def test_the_warning_names_the_simpler_family():
    _, said = told(lambda: fitted("to a Poisson").param_cb("r"))
    assert "Poisson" in said[0]


@pytest.mark.parametrize("which", ["to a Poisson", "to 0"])
def test_the_likelihood_ratio_bound_is_named_where_it_answers(which):
    model = fitted(which)
    for name, ask in BOUNDS.items():
        if which == "to 0" and name in ("mrl", "cs"):
            # (of a unit past 1, which at mu = 0 there is none)
            assert "By any other method" in told(lambda: ask(model))[1][0]
            assert np.isnan(quietly(lambda: ask(model, method="lr"))).all()
            continue
        assert "Use method='lr'" in told(lambda: ask(model))[1][0], name
        found = quietly(lambda: ask(model, method="lr"))
        assert np.isfinite(found).any(), name


def test_it_is_not_named_where_the_fit_refuses_it():
    """An offset run onto the first failure has an unbounded likelihood
    there, and no likelihood-ratio bound."""
    x = [10.0, 10.1, 10.3, 10.9, 12.4, 15.8, 23.0, 41.0]
    model = quietly(lambda: sp.Weibull.fit(x, offset=True))
    assert model.maximum == "no finite maximum"
    with pytest.raises(ValueError):
        model.cb([12.0], method="lr")
    said = told(lambda: model.cb([12.0]))[1]
    assert "method='lr'" not in said[0]


def test_the_likelihood_ratio_bound_is_as_it_was():
    """Of 30 zeros the one-sided upper bound solves 60 mu = chi2_1(0.9)."""
    found, said = told(
        lambda: fitted("to 0").param_cb("mu", method="lr", bound="upper")
    )
    assert said == []
    assert found[0] == pytest.approx(chi2.ppf(0.9, 1) / 60, rel=1e-4)


def test_the_lower_likelihood_ratio_bound_is_the_end_of_the_range():
    """Every mean from 0 up to the upper bound is in the region."""
    found, said = told(
        lambda: fitted("to 0").param_cb("mu", method="lr", bound="lower")
    )
    assert found.tolist() == [0.0] and said == []


def test_the_share_of_zeros_stays():
    """Beside intervals that only touch the Weibull runs to a spike; the
    zeros are a binomial of their own, whose bound does not know of it."""
    model = fitted("zeros and a spike")
    found, said = told(lambda: model.param_cb("f0"))
    n, p = ZEROS + len(ABUT), ZEROS / (ZEROS + len(ABUT))
    half = norm.ppf(0.975) / np.sqrt(n * p * (1 - p))
    np.testing.assert_allclose(
        found, expit(logit(p) + half * np.array([-1, 1])), rtol=1e-4
    )
    assert said == []
    for name in ("alpha", "beta"):
        found, said = told(lambda: model.param_cb(name))
        assert np.isnan(found).all() and len(said) == 1


@pytest.mark.parametrize(
    "state", ["verified", "not proven", "unverified", "local maximum"]
)
def test_any_other_state_keeps_its_bounds(state):
    model = copy.copy(fitted("to a Poisson"))
    with wald_as_computed():
        want = {k: quietly(lambda: ask(model)) for k, ask in BOUNDS.items()}
    model.maximum = state
    for k, ask in BOUNDS.items():
        found, said = told(lambda: ask(model))
        np.testing.assert_array_equal(found, want[k], err_msg=k)
        assert not any("no finite maximum" in s for s in said)


def test_a_fixed_parameter_is_known():
    model = quietly(lambda: sp.Weibull.fit(ABUT, fixed={"alpha": 3.0}))
    model = copy.copy(model)
    model.maximum = "no finite maximum"
    found, said = told(lambda: model.param_cb("alpha"))
    assert found.tolist() == [3.0, 3.0] and said == []


def test_a_restored_model_says_the_same():
    model = fitted("to a Poisson")
    again = sp.from_dict(model.to_dict())
    found, said = told(lambda: again.cb([4]))
    assert np.isnan(found).all() and len(said) == 1


def test_a_refused_argument_is_still_refused():
    with pytest.raises(ValueError, match="alpha_ci"):
        fitted("to 0").cb([1], alpha_ci=2)
    with pytest.raises(ValueError, match="nonsense"):
        fitted("to 0").cb([1], method="nonsense")


def test_the_warning_points_at_the_caller():
    with pytest.warns(UserWarning, match="end of its range") as caught:
        fitted("to 0").cb([1])
    assert [w.filename for w in caught] == [__file__]
    with pytest.warns(UserWarning, match="no finite maximum") as caught:
        fitted("to a Poisson").cb([1])
    assert [w.filename for w in caught] == [__file__]

    # So do those of a bound that is worked out, behind the rule's wrapper
    model = sp.Weibull.fit([3.0, 4, 5, 7, 9])
    model._covariance = np.diag([-1.0, 1.0])
    with pytest.warns(RuntimeWarning, match="is undefined") as caught:
        model.param_cb("alpha")
    assert [w.filename for w in caught] == [__file__]
