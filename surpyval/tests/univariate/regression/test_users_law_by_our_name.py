"""A distribution of the user's own with the name of one of SurPyval's: no
theorem on ours is asked of it, and no formula of ours moves its baseline."""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest

import surpyval as surv


def _mine(name):
    """A Weibull whose shape is ``2 b / (1 + b)``, so below 2 for every
    ``b``, called ``name``."""
    base = type(surv.Weibull)

    class Mine(base):
        __module__ = "users_own"

        def Hf(self, x, alpha, beta):
            return base.Hf(self, x, alpha, 2 * beta / (1 + beta))

        def hf(self, x, alpha, beta):
            return base.hf(self, x, alpha, 2 * beta / (1 + beta))

        def sf(self, x, *params):
            return anp.exp(-self.Hf(x, *params))

        def ff(self, x, *params):
            return 1 - self.sf(x, *params)

        def df(self, x, *params):
            return self.hf(x, *params) * self.sf(x, *params)

        def log_hf(self, x, *params):
            return anp.log(self.hf(x, *params))

        def log_sf(self, x, *params):
            return -self.Hf(x, *params)

        def log_ff(self, x, *params):
            return anp.log(self.ff(x, *params))

        def log_df(self, x, *params):
            return self.log_hf(x, *params) - self.Hf(x, *params)

    own = Mine.__new__(Mine)
    own.__dict__.update(surv.Weibull.__dict__)
    own.name = name
    return own


def _fit(kind, name, x, Z):
    with warnings.catch_warnings():
        # (that a name of ours is not used for it has tests of its own)
        warnings.filterwarnings("ignore", message=".*Weibull")
        law = _mine(name)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = getattr(surv, kind)(law).fit(x, Z)
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("kind", ["AFT", "PH"])
def test_it_is_not_refused_by_a_theorem_on_ours(kind):
    """The covariate explains every age: a shape without a limit closes on
    them, and one that stays below 2 cannot."""
    x, Z = [2, 4, 8, 2, 4, 8], [0, 1, 2, 0, 1, 2]
    with pytest.raises(ValueError, match="one law reproduce every failure"):
        getattr(surv, kind)(surv.Weibull).fit(x, Z)
    model, said = _fit(kind, "Weibull", x, Z)
    other, as_said = _fit(kind, "Mine", x, Z)
    assert model.neg_ll() == pytest.approx(other.neg_ll(), abs=1e-6)
    assert model.maximum == other.maximum and len(said) == len(as_said)
    assert model.maximum_exists is None


@pytest.mark.parametrize("kind", ["AFT", "PH", "PO"])
def test_the_name_changes_nothing(kind):
    """The Weibull's formula for the scale at ``Z = 0`` was used of it, and
    the proportional hazards fit refused."""
    x = [2.0, 4.0, 8.0, 3.0, 5.0, 9.0, 3.5, 14.0, 1.2, 6.0]
    Z = np.array([0, 1, 1, 0, 1, 0, 1, 0, 1, 0]) + 3.0
    model, _ = _fit(kind, "Weibull", x, Z)
    other, _ = _fit(kind, "Mine", x, Z)
    np.testing.assert_array_equal(model.params, other.params)
    assert model.maximum == other.maximum


def _by_calendar_year(first):
    """Ages that grow by ``e^0.3`` a year, with the year as the covariate."""
    rng = np.random.default_rng(20261226)
    Z = first + rng.integers(0, 5, 30).astype(float)
    x = 5.0 * np.exp(0.3 * (Z - first)) * rng.weibull(1.6, 30)
    return np.round(x, 3), Z


@pytest.mark.parametrize("kind", ["AFT", "PH"])
@pytest.mark.parametrize("first", [2018.0, 400.0])
def test_nor_with_a_covariate_far_from_0(kind, first):
    """The log of the age, and that of the baseline's hazard, were our
    Weibull's where a factor is beyond 1e70, or the hazard 1e50: a wrong
    model, with no warning."""
    x, Z = _by_calendar_year(first)
    model, said = _fit(kind, "Weibull", x, Z)
    other, as_said = _fit(kind, "Mine", x, Z)
    np.testing.assert_array_equal(model.params, other.params)
    assert model.maximum == other.maximum and said == as_said
    row = [[first]]
    for name in ("sf", "ff", "hf", "Hf", "df"):
        ours = getattr(model, name)([2.0, 5.0], row)
        np.testing.assert_array_equal(
            ours, getattr(other, name)([2.0, 5.0], row)
        )
    np.testing.assert_array_equal(
        model.qf([0.1, 0.5], row), other.qf([0.1, 0.5], row)
    )


@pytest.mark.parametrize("kind", ["AFT", "PH"])
@pytest.mark.parametrize("factor", [200.0, -200.0])
def test_the_likelihood_is_the_laws_own(kind, factor):
    """At ages and factors far out, against the law itself with the factor
    taken into its scale."""
    law = _mine("Weibull")
    fitter = getattr(surv, kind)(law)
    b = 3.0
    shape = 2 * b / (1 + b)
    # (a scale that brings the ages back, by the log)
    by = factor if kind == "AFT" else factor / shape
    alpha = 5.0 * np.exp(by)
    x, Z = np.array([2.0, 4.0, 7.0]), np.ones((3, 1))
    H = (x / 5.0) ** shape
    with np.errstate(all="ignore"):
        got = fitter.Hf(x, Z, alpha, b, factor)
    np.testing.assert_allclose(got, H, rtol=1e-9)


@pytest.mark.parametrize(
    "model", ["MixtureCure", "PromotionTimeCure", "ZeroInflated"]
)
def test_it_is_not_replaced_by_ours(model):
    """These build their model from the name: they took our Weibull."""
    with pytest.raises(ValueError, match=r"Weibull \(changed\)"):
        getattr(surv, model)(_mine("Weibull"))
