"""``method="exact"`` on the one-parameter families with a pivot (#1639):
the Exponential, Rayleigh and fixed-shape Weibull (chi-square on 2r),
the Poisson (Garwood) and the HPP (Garwood, chi-square on 2N).

The references are the closed forms, computed here with scipy's chi-square
quantiles (double precision on every platform), and the package's own
handbook functions where they are the same interval
(``test_planning.demonstrated_mtbf``, ``poisson_rate_bounds``).
"""

import numpy as np
import pytest
from scipy.stats import chi2

import surpyval as sp
from surpyval.recurrent import HPP, CauseSpecificNHPP
from surpyval.test_planning import demonstrated_mtbf

X = np.array([3.0, 5.0, 8.0, 12.0, 20.0])
#: Type II: 4 failures of 7 units, the 3 survivors removed at the 4th.
X2, C2 = [2.0, 4.0, 7.0, 11.0, 11.0], [0, 0, 0, 0, 1]
N2 = [1, 1, 1, 1, 3]


def chi2_ends(alpha, r):
    return chi2.ppf(alpha, 2 * r), chi2.ppf(1 - alpha, 2 * r)


# -- the chi-square families -------------------------------------------------


def test_exponential_complete_is_the_chi_square_interval():
    model = sp.Exponential.fit(X)
    lo, hi = chi2_ends(0.025, 5)
    S = X.sum()
    np.testing.assert_allclose(
        model.param_cb("failure_rate", method="exact"),
        [lo / (2 * S), hi / (2 * S)],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        model.mean_cb(method="exact"), [2 * S / hi, 2 * S / lo], rtol=1e-12
    )


def test_exponential_type_ii_lower_mtbf_is_the_handbook_bound():
    # Every unit's time counts, the censored ones' too: T = 24 + 3 * 11.
    model = sp.Exponential.fit(X2, C2, N2)
    T = 2 + 4 + 7 + 11 + 3 * 11
    for alpha in (0.05, 0.1, 0.4):
        np.testing.assert_allclose(
            model.mean_cb(alpha_ci=alpha, bound="lower", method="exact"),
            demonstrated_mtbf(T, 4, alpha_ci=alpha, failure_terminated=True),
            rtol=1e-12,
        )


def test_functions_are_the_function_at_the_parameter_ends():
    model = sp.Exponential.fit(X2, C2, N2)
    lam = model.param_cb("failure_rate", alpha_ci=0.1, method="exact")
    t = np.array([1.0, 5.0, 30.0])
    sf = model.cb(t, on="sf", alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(sf, np.exp(-np.outer(t, lam[::-1])))
    ff = model.cb(t, on="ff", alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(ff, -np.expm1(-np.outer(t, lam)))
    Hf = model.cb(t, on="Hf", alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(Hf, np.outer(t, lam))
    hf = model.cb(t, on="hf", alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(hf, np.tile(lam, (3, 1)))
    q = model.quantile_cb([0.1, 0.5], alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(
        q, -np.log1p(-np.array([[0.1], [0.5]])) / lam[::-1]
    )
    mrl = model.mrl_cb([1.0, 4.0], alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(mrl, np.tile(1 / lam[::-1], (2, 1)))
    rmst = model.rmst_cb(10.0, alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(
        rmst, -np.expm1(-10 * lam[::-1]) / lam[::-1], rtol=1e-6
    )
    cs = model.cs_cb(2.0, 5.0, alpha_ci=0.1, method="exact")
    np.testing.assert_allclose(cs, np.exp(-2 * lam[::-1]))
    one = model.cs_cb(2.0, 5.0, alpha_ci=0.1, on="ff", method="exact")
    np.testing.assert_allclose(one, -np.expm1(-2 * lam))


def test_one_sided_bounds_are_the_ends_at_alpha():
    model = sp.Exponential.fit(X)
    two = model.param_cb("failure_rate", alpha_ci=0.1, method="exact")
    lower = model.param_cb(
        "failure_rate", alpha_ci=0.05, bound="lower", method="exact"
    )
    upper = model.param_cb(
        "failure_rate", alpha_ci=0.05, bound="upper", method="exact"
    )
    np.testing.assert_allclose([lower[0], upper[0]], two)
    # sf falls with the rate: its lower bound is at the rate's upper
    sf_low = model.cb(4.0, alpha_ci=0.05, bound="lower", method="exact")
    np.testing.assert_allclose(sf_low, np.exp(-4.0 * upper))


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_shapes_are_the_wald_bounds_shapes(bound):
    model = sp.Exponential.fit(X)
    calls = {
        "param_cb": lambda m: model.param_cb(
            "failure_rate", bound=bound, method=m
        ),
        "cb": lambda m: model.cb([1.0, 2.0, 3.0], bound=bound, method=m),
        "cb scalar": lambda m: model.cb(2.0, bound=bound, method=m),
        "quantile_cb": lambda m: model.quantile_cb(
            [[0.1, 0.5]], bound=bound, method=m
        ),
        "mean_cb": lambda m: model.mean_cb(bound=bound, method=m),
        "mrl_cb": lambda m: model.mrl_cb([1.0, 2.0], bound=bound, method=m),
        "rmst_cb": lambda m: model.rmst_cb([5.0, 9.0], bound=bound, method=m),
        "cs_cb": lambda m: model.cs_cb([1.0, 2.0], 3.0, bound=bound, method=m),
    }
    for name, call in calls.items():
        assert np.shape(call("exact")) == np.shape(call("wald")), name


def test_rayleigh_is_the_chi_square_interval():
    model = sp.Rayleigh.fit(X)
    lo, hi = chi2_ends(0.025, 5)
    S = np.sum(X**2)
    np.testing.assert_allclose(
        model.param_cb("sigma", method="exact"),
        [np.sqrt(S / hi), np.sqrt(S / lo)],
        rtol=1e-12,
    )


def test_weibull_with_its_shape_fixed():
    model = sp.Weibull.fit(X2, C2, N2, fixed={"beta": 1.7})
    lo, hi = chi2_ends(0.05, 4)
    S = np.sum(np.array(N2) * np.array(X2) ** 1.7)
    np.testing.assert_allclose(
        model.param_cb("alpha", alpha_ci=0.1, method="exact"),
        [(2 * S / hi) ** (1 / 1.7), (2 * S / lo) ** (1 / 1.7)],
        rtol=1e-12,
    )
    # the fixed shape is known: its interval is its value
    np.testing.assert_array_equal(
        model.param_cb("beta", method="exact"), [1.7, 1.7]
    )


def test_weibull_with_its_shape_estimated_is_lawless_and_alpha_fixed_refuses():
    # (Lawless's conditional interval: test_exact_lawless.py)
    free = sp.Weibull.fit(X).param_cb("beta", method="exact")
    assert np.all(np.isfinite(free)) and free[0] < free[1]
    with pytest.raises(ValueError, match=r"built with one fixed.*Use"):
        sp.Weibull.fit(X, fixed={"alpha": 9.0}).param_cb(
            "beta", method="exact"
        )


def test_type_i_data_refuse_saying_no_exact_interval_exists():
    model = sp.Exponential.fit(
        [1.0, 2.0, 3.0, 9.0], [0, 0, 0, 1], [1, 1, 1, 4]
    )
    with pytest.raises(ValueError) as error:
        model.param_cb("failure_rate", method="exact")
    message = str(error.value)
    assert "type I" in message and "no exact interval exists" in message
    assert "method='lr'" in message and "demonstrated_mtbf" in message


@pytest.mark.parametrize(
    "x, c, reason",
    [
        ([1.0, 2.0, 3.0, 5.0], [0, 1, 0, 0], "censored at other times"),
        ([[1.0, 2.0], [3.0, 4.0]], [2, 2], "interval censored"),
    ],
)
def test_other_data_refuse(x, c, reason):
    model = sp.Exponential.fit(x, c)
    with pytest.raises(ValueError, match=reason):
        model.cb(1.0, method="exact")


def test_truncated_and_weighted_fits_refuse():
    trunc = sp.Exponential.fit([2.0, 3.0, 5.0], tl=1.0)
    with pytest.raises(ValueError, match="truncated.*method='lr'"):
        trunc.param_cb("failure_rate", method="exact")
    weighted = sp.Exponential.fit(X, w=[1, 2, 1, 1, 0.5])
    with pytest.raises(ValueError, match="weights.*method='wald'"):
        weighted.param_cb("failure_rate", method="exact")


def test_df_offset_and_no_data_refuse():
    with pytest.raises(ValueError, match="density is not monotone"):
        sp.Exponential.fit(X).cb(2.0, on="df", method="exact")
    offset = sp.Exponential.fit(X, offset=True)
    with pytest.raises(ValueError, match="offset.*Use method="):
        offset.param_cb("failure_rate", method="exact")
    bare = sp.Exponential.from_params([0.1])
    with pytest.raises(ValueError, match="no parameter covariance.*Fit it"):
        bare.param_cb("failure_rate", method="exact")


def test_other_families_refuse_by_name():
    with pytest.raises(ValueError, match="no closed-form.*Use method="):
        sp.Gamma.fit(X).cb(2.0, method="exact")


# -- the Poisson -------------------------------------------------------------


def test_poisson_is_garwood():
    counts = [0, 1, 2, 2, 3, 5]
    model = sp.Poisson.fit(counts)
    np.testing.assert_allclose(
        model.param_cb("mu", alpha_ci=0.1, method="exact"),
        np.ravel(sp.poisson_rate_bounds(13, 6, alpha_ci=0.1)),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        model.mean_cb(alpha_ci=0.1, method="exact"),
        model.param_cb("mu", alpha_ci=0.1, method="exact"),
    )
    # the sf rises with the mean
    mu = model.param_cb("mu", method="exact")
    np.testing.assert_allclose(
        model.cb([0, 3], method="exact"),
        np.stack([model.dist.sf(np.array([0, 3]), m) for m in mu], -1),
    )


def test_poisson_with_no_events_has_a_lower_bound_of_zero():
    model = sp.Poisson.fit([0, 0, 0, 0])
    low, high = model.param_cb("mu", method="exact")
    assert low == 0.0
    np.testing.assert_allclose(high, chi2.ppf(0.975, 2) / 8, rtol=1e-12)


def test_poisson_censored_counts_refuse():
    model = sp.Poisson.fit([0, 1, 2, 4], c=[0, 0, 0, 1])
    with pytest.raises(ValueError, match="complete counts.*method='lr'"):
        model.param_cb("mu", method="exact")


# -- the HPP -----------------------------------------------------------------

# Two items to 9 and 7 hours (time terminated): 6 events in 16 hours.
HX = [1, 3, 3, 5, 9, 2, 4, 7]
HI = [1, 1, 1, 1, 1, 2, 2, 2]
HC = [0, 0, 0, 0, 1, 0, 0, 1]


def test_hpp_time_terminated_is_garwood():
    model = HPP.fit(HX, i=HI, c=HC)
    np.testing.assert_allclose(
        model.param_cb("lambda", method="exact"),
        np.ravel(sp.poisson_rate_bounds(6, 16.0)),
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        model.mtbf_cb(4.0, alpha_ci=0.1, bound="lower", method="exact"),
        demonstrated_mtbf(16.0, 6, alpha_ci=0.1),
        rtol=1e-12,
    )
    rate = model.param_cb("lambda", method="exact")
    np.testing.assert_allclose(
        model.iif_cb([1.0, 5.0], method="exact"), np.tile(rate, (2, 1))
    )
    np.testing.assert_allclose(
        model.cif_cb([1.0, 5.0], method="exact"), np.outer([1.0, 5.0], rate)
    )


def test_hpp_failure_terminated_is_chi_square_on_2n():
    model = HPP.fit([1.0, 3.0, 5.0, 8.0])
    np.testing.assert_allclose(
        model.param_cb("lambda", alpha_ci=0.1, method="exact"),
        np.array(chi2_ends(0.05, 4)) / 16.0,
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        model.mtbf_cb(8.0, alpha_ci=0.2, bound="lower", method="exact"),
        demonstrated_mtbf(8.0, 4, alpha_ci=0.2, failure_terminated=True),
        rtol=1e-12,
    )


def test_hpp_mixed_design_refuses():
    model = HPP.fit(
        [1, 3, 5, 9, 2, 4], i=[1, 1, 1, 1, 2, 2], c=[0, 0, 0, 1, 0, 0]
    )
    with pytest.raises(ValueError, match="one kind.*method='wald'"):
        model.iif_cb(1.0, method="exact")


def test_hpp_cause_of_a_cause_specific_nhpp():
    x = [3, 9, 20, 35, 56, 60, 4, 11, 25, 44, 60]
    i = [1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2]
    c = [0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    e = ["a", "b", "a", "b", "a", None, "b", "a", "b", "a", None]
    model = CauseSpecificNHPP.fit(x, i=i, c=c, e=e, dist=HPP)
    # cause a: 5 events in 2 x 60 hours
    rate = np.ravel(sp.poisson_rate_bounds(5, 120.0))
    np.testing.assert_allclose(
        model.iif_cb(60.0, "a", method="exact"), rate, rtol=1e-12
    )
    np.testing.assert_allclose(
        model.cif_cb([10.0, 60.0], "a", method="exact"),
        np.outer([10.0, 60.0], rate),
        rtol=1e-12,
    )
    crow = CauseSpecificNHPP.fit(x, i=i, c=c, e=e)
    with pytest.raises(ValueError, match="HPP cause.*method='wald'"):
        crow.cif_cb(60.0, "a", method="exact")


def test_other_recurrence_models_refuse_exact_on_param_cb():
    from surpyval.recurrent import Duane

    model = Duane.fit([1.0, 3.0, 5.0, 9.0], c=[0, 0, 0, 1])
    with pytest.raises(ValueError, match="no exact bound.*method='wald'"):
        model.param_cb("alpha", method="exact")


# -- exactness ---------------------------------------------------------------


def test_type_ii_exponential_covers_at_its_level():
    # The design, fixed before its first run: 2000 type II samples of 10
    # (stopped at the 6th failure) from an Exponential(0.5), seed 1639;
    # the two-sided 90% interval on the rate must cover the truth within
    # three binomial standard errors of 0.9 (0.0201).
    rng = np.random.default_rng(1639)
    hits = 0
    for _ in range(2000):
        t = np.sort(rng.exponential(2.0, 10))
        x = np.r_[t[:6], t[5]]
        model = sp.Exponential.fit(x, [0] * 6 + [1], [1] * 6 + [4])
        low, high = model.param_cb(
            "failure_rate", alpha_ci=0.1, method="exact"
        )
        hits += low <= 0.5 <= high
    assert abs(hits / 2000 - 0.9) <= 3 * np.sqrt(0.9 * 0.1 / 2000)


# -- review findings ---------------------------------------------------------


def test_mean_cb_after_the_mean_is_cached():
    model = sp.Exponential.fit(X)
    fresh = model.mean_cb(method="exact")
    model.mean()  # (caches it on the model)
    np.testing.assert_array_equal(model.mean_cb(method="exact"), fresh)
    assert fresh[0] < model.mean() < fresh[1]


@pytest.mark.parametrize(
    "model, name",
    [
        (sp.Rayleigh.fit(X2, C2, N2), "sigma"),
        (sp.Weibull.fit(X2, C2, N2, fixed={"beta": 0.7}), "alpha"),
        (sp.Poisson.fit([0, 1, 1, 2, 4, 5]), "mu"),
    ],
)
@pytest.mark.filterwarnings("ignore:alpha_ci is the significance level")
def test_every_function_is_the_model_at_the_parameter_ends(model, name):
    # Each against a model built by from_params at each end of the
    # parameter's interval, one-sided at 0.05 and at 0.7 (past 0.5).
    idx = model.dist.param_map[name]
    for alpha in (0.05, 0.7):
        low, high = (
            model.param_cb(name, alpha_ci=alpha, bound=b, method="exact")[0]
            for b in ("lower", "upper")
        )

        def at(v):
            params = np.array(model.params, dtype=float)
            params[idx] = v
            return model.dist.from_params(params)

        small, large = at(low), at(high)
        # (each parameter here rises with the size of the variable)
        t = np.array([1.0, 3.0, 6.0])
        for on, rising in (("sf", True), ("ff", False), ("Hf", False)):
            got = model.cb(
                t, on=on, alpha_ci=alpha, bound="lower", method="exact"
            )
            np.testing.assert_allclose(
                got, getattr(small if rising else large, on)(t)
            )
        np.testing.assert_allclose(
            model.cb(
                t, on="hf", alpha_ci=alpha, bound="upper", method="exact"
            ),
            small.hf(t),
        )
        np.testing.assert_allclose(
            model.quantile_cb(
                0.3, alpha_ci=alpha, bound="upper", method="exact"
            ),
            large.qf(0.3),
        )
        np.testing.assert_allclose(
            model.mean_cb(alpha_ci=alpha, bound="lower", method="exact"),
            small.mean(),
        )
        np.testing.assert_allclose(
            model.mrl_cb([2.0], alpha_ci=alpha, bound="upper", method="exact"),
            large.mrl([2.0]),
        )
        np.testing.assert_allclose(
            model.cs_cb(
                1.0, 2.0, alpha_ci=alpha, bound="lower", method="exact"
            ),
            small.cs(1.0, 2.0),
        )


def test_poisson_with_no_events_refuses_the_conditional_functions():
    model = sp.Poisson.fit([0, 0, 0])
    for call in (
        lambda: model.mrl_cb([0, 1], method="exact"),
        lambda: model.cs_cb(1, 0, method="exact"),
    ):
        with pytest.raises(ValueError, match="no events.*method='lr'"):
            call()


def test_a_fixed_parameter_refuses():
    model = sp.Exponential.fit(X, fixed={"failure_rate": 0.5})
    with pytest.raises(ValueError, match="fixed at fit time.*Use"):
        model.param_cb("failure_rate", method="exact")
    both = sp.Weibull.fit(X, fixed={"alpha": 9.0, "beta": 2.0})
    with pytest.raises(ValueError, match="fixed at fit time"):
        both.param_cb("alpha", method="exact")


def test_refusals_name_an_alternative_that_works():
    mse = sp.Exponential.fit(X, how="MSE")
    with pytest.raises(ValueError, match="maximum-likelihood fit"):
        mse.param_cb("failure_rate", method="exact")
    with pytest.raises(ValueError, match="Only MLE"):
        mse.cb(2.0, method="exact")
    with pytest.raises(ValueError, match="param_cb\\('p'\\)"):
        sp.Bernoulli.fit([0, 1, 1]).cb(1, method="exact")
    # (a discrete fit's bootstrap is the case bootstrap, #1630: it answers)
    geometric = sp.Geometric.fit([1, 2, 3, 1, 2])
    assert np.all(
        np.isfinite(
            geometric.quantile_cb(
                0.5, method="bootstrap", n_boot=50, random_state=1
            )
        )
    )
    with pytest.raises(
        ValueError,
        match="offers 'wald', 'exact', 'lr', 'bootstrap', 'bca' and "
        "'parametric_bootstrap'",
    ):
        HPP.fit(HX, i=HI, c=HC).cif_cb(2.0, method="no-such")
