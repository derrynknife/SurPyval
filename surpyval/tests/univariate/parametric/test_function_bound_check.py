"""``bound_check`` of a bound on a function (``cb``, ``quantile_cb``,
``mean_cb``): the model fitted again with the function held at the bound.

The references are written out here: an Exponential's drop in closed form;
a Weibull's and a ``WeibullPH``'s from a likelihood this module writes, with
the scale solved from the function held and the rest minimised by scipy; an
``ExponentialAH``'s from the same model without its redundant column. The
bounds known to be short are those of #1926, #2049 and #2026.
"""

import re
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar
from scipy.special import gamma, log_ndtr
from scipy.stats import norm

import surpyval as surv
from surpyval._likelihood_ratio import check as after_search
from surpyval.tests._helpers import fresh_conformance_fit
from surpyval.univariate.parametric import _bound_check, _function_check
from surpyval.univariate.regression._likelihood import model_log_window
from surpyval.utils.no_maximum import fit_anyway

X = np.array([2.9, 4.4, 5.8, 6.7, 8.1, 9.0, 10.4, 11.9, 13.6, 17.2])
C = np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 1])
N = np.array([1, 2, 1, 3, 1, 1, 2, 1, 1, 2])
Z = np.array([1.0, 1, 0, 1, 0, 1, 0, 0, 1, 0])
#: A covariate row of the registry's regressions.
ROW = [[0.5, 1.0]]
#: Every function, and what it is asked at.
ASKED = [
    ("sf", 8.0),
    ("ff", 8.0),
    ("Hf", 8.0),
    ("hf", 8.0),
    ("df", 8.0),
    ("quantile", 0.1),
    ("mean", None),
]


@pytest.fixture(scope="module")
def weibull():
    return surv.Weibull.fit(X, c=C, n=N)


@pytest.fixture(scope="module")
def ph():
    return surv.WeibullPH.fit(X, Z, c=C, n=N)


def _plant(monkeypatch, model, on, value):
    """``model`` whose bound on ``on`` is ``value``."""
    name = {"quantile": "quantile_cb", "mean": "mean_cb"}.get(on, "cb")
    monkeypatch.setattr(
        model, name, lambda *a, **k: np.array(value), raising=False
    )


# -- against references written here ------------------------------------------


def _scale_for(on, x, held, beta):
    """The Weibull scale at which the function is ``held``, at a shape."""
    if on == "sf":
        return x / (-np.log(held)) ** (1 / beta)
    if on == "ff":
        return x / (-np.log1p(-held)) ** (1 / beta)
    if on == "Hf":
        return x / held ** (1 / beta)
    if on == "hf":
        return (beta * x ** (beta - 1) / held) ** (1 / beta)
    if on == "quantile":
        return held / (-np.log1p(-x)) ** (1 / beta)
    return held / gamma(1 + 1 / beta)


def _weibull_neg_ll(alpha, beta, risk=1.0):
    H = risk * (X / alpha) ** beta
    log_h = np.log(risk * beta / alpha) + (beta - 1) * np.log(X / alpha)
    return -float(np.sum(N * ((C == 0) * log_h - H)))


@pytest.mark.parametrize("on, x", [(on, x) for on, x in ASKED if on != "df"])
@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
def test_a_weibulls_drops(weibull, on, x, alpha_ci):
    check = weibull.bound_check(x, on=on, alpha_ci=alpha_ci)
    assert check.status == ["agrees", "agrees"], check
    assert check.agrees is True
    for held, drop in zip(check.held, check.drop):
        best = minimize_scalar(
            lambda b: _weibull_neg_ll(_scale_for(on, x, held, b), b),
            bounds=(0.3, 12),
            method="bounded",
            options={"xatol": 1e-10},
        ).fun
        want = 2 * (best - weibull.neg_ll())
        assert drop == pytest.approx(want, rel=1e-7)


@pytest.mark.parametrize("on, x", [("sf", 8.0), ("quantile", 0.5)])
def test_a_proportional_hazards_drops(ph, on, x):
    check = ph.bound_check(x, on=on, Z=[1.0])
    assert check.status == ["agrees", "agrees"], check

    def held_neg_ll(theta, held):
        beta, coef = np.exp(theta[0]), theta[1]
        H = -np.log(held if on == "sf" else 1 - x)
        t = x if on == "sf" else held
        alpha = t / (H / np.exp(coef)) ** (1 / beta)
        return _weibull_neg_ll(alpha, beta, np.exp(coef * Z))

    for held, drop in zip(check.held, check.drop):
        best = minimize(
            held_neg_ll,
            [np.log(ph.params[1]), ph.params[2]],
            args=(held,),
            method="Nelder-Mead",
            options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
        ).fun
        assert drop == pytest.approx(2 * (best - ph.neg_ll()), rel=1e-6)


def test_an_exponentials_drop_is_its_closed_form():
    model = surv.Exponential.fit(X, c=C, n=N)
    r, total = float(N[C == 0].sum()), float((N * X).sum())
    check = model.bound_check(5.0, on="sf", values=[0.4, 0.9])
    rate = -np.log(check.held) / 5.0
    want = 2 * (rate * total - r * np.log(rate) - r + r * np.log(r / total))
    np.testing.assert_allclose(check.drop, want, rtol=1e-7)
    assert check.status == ["agrees", "agrees", "outside", "outside"]


# -- a bound moved is told apart ----------------------------------------------


@pytest.mark.parametrize(
    "which, on, x",
    [
        *(("plain", on, x) for on, x in ASKED),
        *(("regression", *ASKED[k]) for k in (0, 4, 5)),
    ],
)
def test_a_bound_moved_by_one_percent(weibull, ph, which, on, x, monkeypatch):
    model = weibull if which == "plain" else ph
    row = {} if which == "plain" else {"Z": [1.0]}
    right = model.bound_check(x, on=on, alpha_ci=0.2, **row)
    assert right.status == ["agrees", "agrees"], right
    for share, says in ((0.99, "short"), (1.01, "past")):
        moved = right.estimate + share * (right.held - right.estimate)
        _plant(monkeypatch, model, on, moved)
        check = model.bound_check(x, on=on, alpha_ci=0.2, **row)
        assert check.status == [says, says], check
        assert check.agrees is False


# -- the bounds known to be short ---------------------------------------------


@pytest.mark.parametrize(
    "on, x, alpha_ci, short, reaches",
    [
        # #1926: what the search gave, and a profile in 50 digits
        ("sf", 9.0, 0.05, 0.682055, 0.6816739),
        ("quantile", 0.5, 0.01, 10.0422, 10.027409),
    ],
)
def test_an_offset_exponentials_short_bounds(
    on, x, alpha_ci, short, reaches, monkeypatch
):
    model = fresh_conformance_fit("Exponential[offset]")
    right = model.bound_check(x, on=on, alpha_ci=alpha_ci, values=reaches)
    assert right.status == ["agrees", "agrees", "on the edge"], right
    _plant(monkeypatch, model, on, [short, right.held[1]])
    check = model.bound_check(x, on=on, alpha_ci=alpha_ci)
    assert check.status == ["short", "agrees"], check


@pytest.mark.parametrize(
    "on, x, returned, reaches",
    [("quantile", 0.5, 14.8458, 15.2447), ("hf", 11.57, 0.16273, 0.16601)],
)
@fit_anyway()
def test_an_offset_running_off_to_infinity(
    on, x, returned, reaches, monkeypatch
):
    # #1926: the fit has no finite maximum, and the likelihood with the
    # function held has a second one, at a moderate offset
    t = np.full(20, 13.2959)
    t[[6, 8, 9, 13, 14, 15, 17, 18]] = [
        13.0102, 7.8023, 9.1005, 12.2346, 12.6036, 12.505, 12.957, 11.844
    ]  # fmt: skip
    c = (t == 13.2959).astype(int)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(t, c=c, offset=True)
    assert model.maximum == "no finite maximum"
    _plant(monkeypatch, model, on, returned)
    check = model.bound_check(
        x, on=on, alpha_ci=0.2, bound="upper", values=0.999 * reaches
    )
    # (the numbers are the two-sided bound's, whose drop is 1.6424)
    assert check.drop[0] < 1.52, check
    assert check.drop[1] < 1.6424, check


@pytest.mark.parametrize(
    "x, c, on, at, alpha_ci, returned",
    [
        # #2026: the ends 0.33 gave
        (
            [2.699, 6.577, 8.856, 9.75, 9.949] + [11.543] * 10,
            [0] * 5 + [1] * 10,
            "sf",
            5.0,
            0.05,
            [0.76567, 0.99155],
        ),
        (
            [1.514, 2.107, 4.897, 8.462, 9.037] + [10.0] * 7,
            [0] * 5 + [1] * 7,
            "quantile",
            0.3,
            0.2,
            [4.08461, 12.31452],
        ),
    ],
)
def test_a_limited_failure_fits_short_bounds(
    x, c, on, at, alpha_ci, returned, monkeypatch
):
    model = surv.Weibull.fit(x, c, lfp=True)
    now = model.bound_check(at, on=on, alpha_ci=alpha_ci)
    assert now.status == ["agrees", "agrees"], now
    _plant(monkeypatch, model, on, [now.held[0], returned[1]])
    check = model.bound_check(at, on=on, alpha_ci=alpha_ci)
    assert check.status == ["agrees", "short"], check


def test_an_additive_fit_with_a_redundant_column(monkeypatch):
    # #2049: the fit without the column has the right bounds. With it the
    # search stops short on some processors and not on others, so the short
    # bound is planted.
    rng = np.random.default_rng(0)
    group = rng.integers(0, 2, 40).astype(float)
    x = rng.exponential(10, 40).round(2) + 0.01
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.ExponentialAH.fit(x, np.column_stack([group, 1 - group]))
        fewer = surv.ExponentialAH.fit(x, group)
    want = fewer.bound_check(10.0, on="sf", Z=[1.0])
    assert want.status == ["agrees", "agrees"], want
    for lower, says in ((want.held[0], "agrees"), (0.2286787, "short")):
        _plant(monkeypatch, model, "sf", [lower, want.held[1]])
        check = model.bound_check(10.0, on="sf", Z=[1.0, 0.0])
        assert check.status == [says, "agrees"], check


def test_a_beta4s_bound_is_never_confirmed(monkeypatch):
    x = np.random.default_rng(11).beta(3, 4, 60) * 5 + 1
    model = surv.Beta4.fit(x)
    at, inside = 3.2159152585757536, [0.97919, 0.85694, 1.633688, 4.787615]
    asked = {"on": "sf", "bound": "upper", "alpha_ci": 0.025}
    with pytest.warns(RuntimeWarning, match="can be short") as said:
        check = model.bound_check(at, **asked)
    assert "agrees" not in check.status, check
    text = " ".join(str(w.message) for w in said)
    assert "bound_check" not in text and "status this check" not in text
    assert "method='bootstrap'" in text
    # (nor is one on a parameter)
    with pytest.warns(RuntimeWarning, match="can be short"):
        check = model.bound_check("alpha")
    assert "agrees" not in check.status, check
    # The search can miss a part of the region near the poles of the
    # likelihood, and so does the check: the drop at this bound is as
    # expected, and a point of the region goes past it. (The bound is given,
    # as the processor's rounding decides whether the search misses it.)
    other = model.with_params(inside)
    drop = 2 * (-np.log(other.df(x)).sum() - model.neg_ll())
    _plant(monkeypatch, model, "sf", [0.53892957])
    check = model.bound_check(at, **asked)
    assert drop < check.expected
    assert other.sf(at) > check.held[0] + 0.004
    assert check.status == ["not confirmed"], check
    assert check.agrees is False
    assert "allow a shape below 1" in str(check)
    assert "did not reach" not in str(check)


def test_a_beta4_with_its_ends_held_is_confirmed():
    x = np.random.default_rng(11).beta(3, 4, 30)
    model = surv.Beta4.fit(x, fixed={"a": 0.0, "b": 1.0})
    assert model.bound_check(0.4, on="sf").agrees is True
    advice = _bound_check.function_advice(model, "sf", 0.4, 0.05, "lower")
    assert "bound_check(0.4, on='sf'" in advice


# -- a side at the end of a function's range ----------------------------------


def test_a_density_at_its_highest_is_open():
    # lambda exp(-lambda x) is at most 1 / (e x), inside the region here
    model = surv.Exponential.fit(X, c=C, n=N)
    check = model.bound_check(12.0, on="df")
    assert check.held[1] == pytest.approx(1 / (12.0 * np.e), rel=1e-6)
    assert check.status == ["agrees", "open"], check
    assert check.agrees is None


def test_a_function_before_the_lives_start_is_open(weibull, ph):
    # sf is 1 there whatever the parameters are, so its bound is exact and
    # nothing holds it at another value
    for t in (0.0, -1.0):
        for on in ("sf", "ff", "Hf"):
            check = weibull.bound_check(t, on=on)
            assert check.status == ["open", "open"], (t, on)
            assert check.agrees is None
        assert ph.bound_check(t, on="sf", Z=[1.0]).status == ["open", "open"]


BETA = [0.2, 0.35, 0.4, 0.55, 0.7, 0.3]


@pytest.mark.parametrize(
    "fit, known, other",
    [
        (lambda: surv.Beta.fit(BETA), (0.0, 1.0, 1.2), ()),
        # Ends that are parameters are known where they were fixed
        (
            lambda: surv.Beta4.fit(BETA, fixed={"a": 0.0, "b": 1.0}),
            (-0.1, 0.0, 1.0, 1.2),
            (),
        ),
        (lambda: surv.Uniform.fit(BETA, fixed={"a": 0.0}), (-0.1,), (5.0,)),
        (
            lambda: surv.Weibull.fit(X, offset=True, fixed={"gamma": 2.0}),
            (1.0, 2.0),
            (1e9,),
        ),
    ],
    ids=["Beta", "Beta4", "Uniform", "offset"],
)
def test_a_function_past_a_known_end_is_open(fit, known, other):
    model = fit()
    for t in known:
        assert model.bound_check(t, on="sf").status == ["open", "open"], t
    for t in other:
        assert model.bound_check(t, on="sf").status[1] == "not held", t


@pytest.mark.parametrize(
    "fixed, planted, want",
    [
        ({}, 0.0, "not held"),
        ({"f0": 0.2}, 0.2, "open"),
    ],
    ids=["estimated", "fixed"],
)
def test_the_share_that_fails_at_0_is_known_only_where_it_was_fixed(
    fixed, planted, want, monkeypatch
):
    # At 0 the failed share of a zero-inflated fit is f0: a planted upper
    # bound of 0 is short of what an estimated one can be
    model = surv.Weibull.fit(np.append(X, [0.0, 0.0]), zi=True, fixed=fixed)
    assert model.bound_check(0.0, on="ff").status == (
        ["open", "open"] if fixed else ["agrees", "agrees"]
    )
    _plant(monkeypatch, model, "ff", [planted, planted])
    assert model.bound_check(0.0, on="ff").status == ["open", want]


def test_the_share_that_ever_fails_is_not_known_past_a_known_end(monkeypatch):
    # A Beta's lives end at 1, where the surviving share is 1 - p: a planted
    # upper bound of 0 is short of what an estimated one can be
    c = [0] * len(BETA) + [1, 1]
    model = surv.Beta.fit([*BETA, 0.98, 0.98], c=c, lfp=True)
    # (its density there is 0 whatever the share is)
    assert model.bound_check(1.2, on="df").status == ["open", "open"]
    check = model.bound_check(1.2, on="sf", bound="upper")
    assert check.status == ["agrees"], check
    _plant(monkeypatch, model, "sf", [0.0, 0.0])
    assert model.bound_check(1.0, on="sf").status == ["open", "not held"]


@pytest.mark.parametrize("other, name", [("R", "sf"), ("F", "ff")])
def test_the_other_names_of_sf_and_ff(weibull, ph, other, name):
    for model, more in ((weibull, {}), (ph, {"Z": [1.0]})):
        check = model.bound_check(8.0, on=other, **more)
        same = model.bound_check(8.0, on=name, **more)
        assert repr(check) == repr(same) and check.on == name
        assert check.agrees


def test_a_regressions_function_past_a_known_end_is_open():
    model = surv.PH(surv.Beta).fit(BETA, [0, 1, 0, 1, 0, 1])
    for t in (0.0, 1.0, 1.2):
        check = model.bound_check(t, on="sf", Z=[1.0])
        assert check.status == ["open", "open"], t


def test_a_function_that_is_0_past_the_data_is_not_held(weibull):
    # Here other parameters do bring it above 0
    check = weibull.bound_check(1e6, on="sf")
    assert list(check.held) == [0, 0]
    assert check.status == ["open", "not held"] and check.agrees is False


def test_a_bound_at_the_smallest_double_is_0(weibull, monkeypatch):
    # A search for 0 stops there: a lower bound of it is the end of its
    # space, as 0 is, and an upper one cannot be held
    _plant(monkeypatch, weibull, "sf", [2.3e-308, 2.3e-308])
    check = weibull.bound_check(8.0, on="sf")
    assert check.status == ["open", "not held"], check
    assert np.isnan(check.drop).all()
    assert check.held[0] == 2.3e-308


def test_a_bound_just_above_the_smallest_doubles_is_held():
    # The upper bound is 1.004e-304, the lower 0
    x = 10 * np.random.default_rng(1).weibull(2, 40)
    check = surv.Exponential.fit(x).bound_check(9609.91223514023, on="sf")
    assert 0 < check.held[1] < 1e-303
    assert check.status == ["open", "agrees"], check


def test_an_end_on_the_data_is_open():
    model = surv.Uniform.fit([1.0, 2.0, 3.5, 4.0, 6.0])
    assert model.bound_check(3.0, on="df").status == ["agrees", "open"]


def test_a_quantile_never_reached_is_open():
    model = surv.Weibull.fit(
        [2.699, 6.577, 8.856, 9.75, 9.949] + [11.543] * 10,
        [0] * 5 + [1] * 10,
        lfp=True,
    )
    check = model.bound_check(0.5, on="quantile")
    assert np.isinf(check.held[1])
    assert check.status == ["agrees", "open"], check


def test_zeros_in_the_data_keep_their_mass():
    # with units dead on arrival the share cannot be 0: there they would
    # count by the density at 0, another likelihood, and the drop was 0.38
    model = surv.Exponential.fit([0, 0, 1.2, 2.5, 3.1, 4.4, 7.0], zi=True)
    for on, x in (("sf", 3.0), ("mean", None)):
        check = model.bound_check(x, on=on)
        assert check.status == ["agrees", "agrees"], check


# -- the arguments ------------------------------------------------------------


@pytest.mark.parametrize("bound", ["lower", "upper"])
@pytest.mark.parametrize("alpha_ci", [0.05, 0.5, 0.7])
def test_one_sided(weibull, bound, alpha_ci):
    check = weibull.bound_check(8.0, on="sf", bound=bound, alpha_ci=alpha_ci)
    assert check.sides == [bound]
    assert check.status == ["agrees"], check


def test_another_method_has_a_p_value_and_no_verdict(ph):
    check = ph.bound_check(8.0, on="sf", Z=[1.0], method="wald")
    assert np.isnan(check.expected) and check.status == ["", ""]
    assert ((check.p_value > 0.01) & (check.p_value < 0.2)).all()
    check = ph.bound_check(
        0.5,
        on="quantile",
        Z=[1.0],
        method="bootstrap",
        bound_options={"n_boot": 20, "random_state": 1},
    )
    assert np.isfinite(check.drop).all()


@pytest.mark.parametrize(
    "kwargs, words",
    [
        ({"on": "rmst"}, "sf, ff, Hf, hf, df, param, quantile, mean"),
        ({"x": [1.0, 2.0]}, "one bound at a time; got 2"),
        ({"x": None}, "give the points to check"),
        ({"x": 2.0, "on": "quantile"}, "strictly between 0 and 1"),
        ({"on": "mean"}, "takes no x"),
        ({"values": 1.5}, "sf can be held only within its range, 0 to 1"),
        ({"bound_options": {"on": "ff"}}, "own argument"),
        ({"bound_options": {"boots": 9}}, "not a keyword of cb.*n_boot"),
    ],
)
def test_an_argument_it_does_not_take_is_refused(weibull, kwargs, words):
    with pytest.raises(ValueError, match=words):
        weibull.bound_check(**{"x": 8.0, "on": "sf", **kwargs})


def test_the_covariate_row(ph):
    with pytest.raises(ValueError, match="Z: give the covariate row"):
        ph.bound_check(8.0, on="sf")
    with pytest.raises(ValueError, match="one covariate row"):
        ph.bound_check(8.0, on="sf", Z=[[0.0], [1.0]])
    with pytest.raises(ValueError, match="Z: on='param'.*Leave Z out"):
        ph.bound_check("beta", Z=[1.0])


def test_a_model_it_cannot_check_is_refused():
    discrete = surv.Poisson.fit([1, 2, 2, 3, 5, 4])
    with pytest.raises(ValueError, match="discrete.*on='ff'"):
        discrete.bound_check(0.5, on="quantile")
    assert discrete.bound_check(3, on="ff").agrees is True
    weighted = surv.Weibull.fit(X, w=N)
    with pytest.raises(ValueError, match=r"weights w.*cb\(method='wald'\)"):
        weighted.bound_check(8.0, on="sf")
    with pytest.raises(ValueError, match="no likelihood-ratio"):
        surv.GammaAH.fit(X, Z).bound_check(8.0, on="sf", Z=[1.0])


# -- the result ---------------------------------------------------------------


def test_print_and_plot(weibull, ph):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    check = ph.bound_check(8.0, on="sf", Z=[1.0])
    assert "cb(8.0, on='sf', Z=[1.0]), two-sided" in str(check)
    np.testing.assert_array_equal(check.Z, [[1.0]])
    assert check.plot().get_xlabel() == "sf at x = 8"
    check = weibull.bound_check(0.1, on="quantile")
    assert "quantile_cb(0.1), two-sided" in str(check)
    assert check.plot().get_xlabel() == "Quantile at p = 0.1"
    assert "mean_cb(), two-sided" in str(weibull.bound_check(on="mean"))
    plt.close("all")


def test_a_refit_not_settled_is_not_confirmed(weibull, monkeypatch):
    # a drop as expected counts only at a verified maximum; a smaller one
    # shows the bound short whatever the refit reached
    own = _function_check.FunctionProblem.hold

    def hold(self, *args):
        out = own(self, *args)
        return _function_check.Refit(out.z, out.neg_ll, False)

    monkeypatch.setattr(_function_check.FunctionProblem, "hold", hold)
    monkeypatch.setattr(
        _function_check.FunctionProblem, "hold_wide", lambda *a: None
    )
    assert weibull.bound_check(8.0, on="sf").status == ["not confirmed"] * 2
    model = surv.Weibull.fit(X, c=C, n=N)
    est = float(model.sf(8.0))
    _plant(monkeypatch, model, "sf", [est - 0.02, est + 0.02])
    assert model.bound_check(8.0, on="sf").status == ["short", "short"]


def test_it_uses_nothing_of_the_likelihood_ratio_searches():
    code = (
        "import sys, surpyval as s, numpy as np\n"
        "from surpyval.univariate.parametric import _function_check as f\n"
        "names = {k for k, v in vars(f).items()\n"
        "         if '_likelihood_ratio' in getattr(v, '__module__', '')}\n"
        "assert not names, names\n"
        "x = [3, 4, 6, 7, 9]\n"
        "m = s.Weibull.fit(x)\n"
        "r = s.WeibullPH.fit(x, [0, 1, 0, 1, 1])\n"
        "row = np.array([[1.0]])\n"
        "calls = []\n"
        "def trace(frame, event, arg):\n"
        "    if '_likelihood_ratio' in frame.f_code.co_filename:\n"
        "        calls.append(frame.f_code.co_name)\n"
        "sys.setprofile(trace)\n"
        "f.plain_problem(m, 'sf', 5.0).hold(0.4)\n"
        "f.regression_problem(r, 'mean', None, row).hold(6.0)\n"
        "sys.setprofile(None)\n"
        "assert not calls, set(calls)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# -- the warnings that send a user here ---------------------------------------


@pytest.mark.usefixtures("searched_for")
@pytest.mark.parametrize("bound", ["two-sided", "upper"])
@pytest.mark.parametrize(
    "fixture, ask, compare",
    [
        ("Weibull", lambda m, **k: m.cb(9.0, on="R", **k), "'bootstrap'"),
        ("Weibull", lambda m, **k: m.quantile_cb(0.1, **k), "'bootstrap'"),
        ("Weibull", lambda m, **k: m.mean_cb(**k), "'bootstrap'"),
        ("ExponentialPH", lambda m, **k: m.cb(5.0, ROW, on="hf", **k), "cb"),
        (
            "ExponentialPH",
            lambda m, **k: m.quantile_cb(0.1, ROW, **k),
            "quantile_cb",
        ),
        ("ExponentialPH", lambda m, **k: m.mean_cb(ROW, **k), "mean_cb"),
    ],
)
def test_the_warning_gives_the_call(fixture, ask, compare, bound, monkeypatch):
    model = fresh_conformance_fit(fixture)
    kw = {"alpha_ci": 0.1, "bound": bound, "method": "lr"}
    with monkeypatch.context() as mp:
        mp.setattr(after_search, "side_reason", lambda *a: "witness")
        with pytest.warns(RuntimeWarning, match="not confirmed") as said:
            ask(model, **kw)
    text = str(said[0].message)
    call = re.search(r"Check it with (bound_check\(.*?\)), which", text)
    assert call and compare in text, text
    monkeypatch.undo()
    check = eval(f"model.{call.group(1)}", {"model": model})
    assert check.agrees is True, check
    assert check.bound == bound and check.alpha_ci == 0.1


def test_several_points_are_checked_one_a_call(weibull, ph):
    advice = _bound_check.function_advice
    text = advice(weibull, "F", [1.0, 2.0], 0.05, "two-sided")
    assert "bound_check(x, on='ff', alpha_ci=0.05) (one x a call)" in text
    text = advice(ph, "sf", [1.0], 0.05, "lower", [[0.0], [1.0]])
    assert "Z=row" in text and "one covariate row a call" in text


@pytest.mark.parametrize("on", ["qf", "SF", None, ["sf"]])
def test_an_on_that_is_no_function_gets_the_bounds_own_refusal(weibull, on):
    # The advice for a warning is made before the search looks at ``on``.
    with pytest.raises(ValueError, match="'on' must be one of"):
        weibull.cb(8.0, on=on, method="lr")


def test_a_bound_it_does_not_take_is_not_sent_here():
    advice = _bound_check.function_advice
    weighted = surv.Weibull.fit(X, w=N)
    assert advice(weighted, "sf", 8.0, 0.05, "two-sided") is None
    counts = surv.Poisson.fit([1, 2, 2, 3, 5, 4])
    assert advice(counts, "quantile", 0.5, 0.05, "two-sided") is None
    assert advice(counts, "ff", 3, 0.05, "two-sided")


def test_issue_2043_a_regressions_windows_without_their_digits():
    # With the quantile held far out every life is long past its window, whose
    # probability, a difference of two values of ff that are 1 to the last
    # digit, was taken as the smallest number there is: a "better fit", by
    # 1,336 in the drop. Such a refit was then refused, as its likelihood was
    # not known. The likelihood now takes such a window from the survival
    # function, and is right wherever the refits go.
    x = [5.413, 26.348, 6.311, 7.156, 8.864, 1.67, 7.091, 5.369, 5.19]
    x += [12.248, 21.364, 5.901, 4.299, 5.397, 25.767, 5.828, 12.677]
    x += [6.791, 5.771, 6.568, 2.71]
    z = [-0.609, -1.38, 0.765, -0.538, -0.393, -1.247, -1.087, 0.682]
    z += [-1.383, 0.485, 1.23, -1.617, 0.683, 0.011, -1.349, -2.592, 1.471]
    z += [0.275, 0.705, 0.682, 0.936]
    tl = [3.423, 2.848, 1.267, 3.362, 2.255, 1.1, 2.45, 3.478, 4.947]
    tl += [2.176, 3.543, 0.615, 0.019, 4.004, 2.966, 3.533, 3.366, 4.46]
    tl += [1.194, 1.135, 2.006]
    tr = [16.557, 37.239, 36.112, 50.415, 50.715, 20.293, 30.894, 43.706]
    tr += [40.981, 13.452, 43.815, 28.437, 32.955, 26.129, 34.546, 38.569]
    tr += [32.416, 16.505, 16.748, 24.592, 49.032]
    Z = np.reshape(z, (-1, 1))
    model = surv.LogNormalAFT.fit(x, Z, tl=tl, tr=tr)
    base = model.neg_ll()

    def exact(theta):
        # (a window from the smaller tail, by its log)
        mu, sigma, beta = theta
        a, b = ((np.log(v) - mu + beta * Z[:, 0]) / sigma for v in (tl, tr))
        flip = a > 0
        a, b = np.where(flip, -b, a), np.where(flip, -a, b)
        low, high = log_ndtr(a), log_ndtr(b)
        window = high + np.log(-np.expm1(low - high))
        u = (np.log(x) - mu + beta * Z[:, 0]) / sigma
        return -np.sum(norm.logpdf(u) - np.log(sigma * np.array(x)) - window)

    assert exact(model.params) == pytest.approx(base, rel=1e-10)
    row = np.array([[-0.2]])
    problem = _function_check.regression_problem(model, "quantile", 0.1, row)
    try:
        held = problem.hold(1e18)
    except _function_check.NotKnown:
        pass  # (an answer too)
    else:
        # A point whose likelihood is right, and no maximum that is verified
        theta = problem.surface.theta(held.z)
        assert exact(theta) == pytest.approx(held.neg_ll, abs=1e-4)
        assert not held.verified and held.neg_ll > base
    # A coefficient held far out, by the ordinary fit: 28,091 in the drop
    # once, and refused after that
    refits = _bound_check._regression_problem(model, "coef_0")
    with warnings.catch_warnings():
        # (no finite maximum with it there: sigma runs on)
        warnings.simplefilter("ignore")
        far = refits.fit(10.0, None)
    assert far.neg_ll() == pytest.approx(exact(far.params), abs=1e-8)
    assert far.neg_ll() > base
    assert refits.fit(0.0, None).neg_ll() > base
    # And with nothing left to fit
    mu, sigma, beta = model.params
    alone = surv.LogNormalAFT.fit(
        x, Z, tl=tl, tr=tr, fixed={"mu": mu, "sigma": sigma}
    )
    refits = _bound_check._regression_problem(alone, "coef_0")
    at = (mu, sigma, 10.0)
    assert refits.fit(10.0, None).neg_ll() == pytest.approx(
        exact(at), rel=1e-10
    )
    assert exact(at) > base + 100
    assert refits.fit(beta, None).neg_ll() == pytest.approx(base, abs=1e-6)


def test_a_regressions_window_below_the_smallest_number():
    # The last unit's hazard ratio is exp(-760) with the coefficient at -95:
    # its probability of failing in the window it was seen in is out of a
    # double's range, and so is what its log would be taken of. The same
    # floor stood for that and for its probability of failing after 5.1,
    # where it was last seen, and the two cancelled. Their logs are taken
    # with that of the ratio apart now, and the likelihood is right.
    x = np.array([3.1, 5.4, 2.2, 7.9, 4.6, 6.3, 3.8, 5.1])
    c = np.array([0, 0, 0, 0, 0, 0, 0, 1])
    z = np.array([0.4, -0.8, 1.1, -0.3, 0.9, -1.2, 0.2, 8.0])
    tl, tr = 1.0, 12.0
    model = surv.ExponentialPH.fit(x, z[:, None], c=c, tl=tl, tr=tr)

    def exact(log_rate, beta):
        log_h = log_rate + beta * z
        h = np.exp(log_h)

        def window(low):
            # (from ``low`` to ``tr``; h times its width where that is tiny)
            width = h * (tr - low)
            few = width < 1e-12
            gone = np.log(-np.expm1(-np.where(few, 1.0, width)))
            return -h * low + np.where(few, log_h + np.log(tr - low), gone)

        rows = np.where(c == 0, log_h - h * x, window(x)) - window(tl)
        return -rows.sum()

    def by_the_model(log_rate, beta):
        return model.model.neg_ll(model.data, np.exp(log_rate), beta)

    # (the rates leave the unit with z = -1.2 one of about 0.1)
    fitted = np.log(model.params[0]), model.params[1]
    for at in (fitted, (-74.0, -60.0), (-116.0, -95.0)):
        assert by_the_model(*at) == pytest.approx(exact(*at), abs=1e-9)
    refits = _bound_check._regression_problem(model, "coef_0")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for beta in (-60.0, -95.0):
            refits.fit(beta, None)


def test_issue_2043_an_error_that_cannot_change_the_verdict(monkeypatch):
    # With alpha held at 1e6 the likelihood of these 46 truncated lives could
    # be off by 9e-5, and its drop of 4.8997 is 1.7 from the 6.635 allowed:
    # inside, whatever the error. (It is known to 1e-10 now that a window
    # above the median is taken from the survival function; the error it had
    # is put in the place of today's.)
    r = np.random.default_rng([34, 2])
    p, n = int(r.integers(1, 4)), int(r.integers(25, 90))
    rows = np.round(r.normal(size=(6 * n, p)), 3)
    phi = np.exp(rows @ r.normal(0, 0.5, p))
    u = r.random(6 * n)
    H = np.log1p((1 / u - 1) / phi)
    x = np.maximum(np.round(10 * H ** (1 / r.uniform(0.8, 2.5)), 3), 1e-3)
    q = np.quantile(x, [0.05, 0.35, 0.65, 0.95])
    tl = np.round(r.uniform(0, q[1], x.size), 3)
    tr = np.round(r.uniform(q[2], 1.6 * q[3], x.size), 3)
    k = np.flatnonzero((x > tl + 1e-3) & (x < tr - 1e-3))[:n]
    x, rows, tl, tr = x[k], rows[k], tl[k], tr[k]
    model = surv.WeibullPO.fit(x, rows, tl=tl, tr=tr)
    held = surv.WeibullPO.fit(x, rows, tl=tl, tr=tr, fixed={"alpha": 1e6})
    at = held._eval_params()
    assert _function_check.rows_error(model.model, model.data, at) < 1e-10
    error = 9e-5

    def exact(theta):
        # (sf is 1 / (1 + odds), so a window is a difference of odds, taken
        # by expm1, over a product)
        (alpha, beta), coefs = theta[:2], theta[2:]
        log_phi = -rows @ coefs  # (of the odds of failure)
        H, low, high = ((v / alpha) ** beta for v in (x, tl, tr))
        gap = high - low
        window = log_phi + low + np.log(np.expm1(gap))
        window -= np.logaddexp(0, log_phi + np.log(np.expm1(low)))
        window -= np.logaddexp(0, log_phi + np.log(np.expm1(high)))
        density = np.log(beta / x) + np.log(H) + H + log_phi
        density -= 2 * np.logaddexp(0, log_phi + np.log(np.expm1(H)))
        return -np.sum(density - window)

    assert exact(model.params) == pytest.approx(model.neg_ll(), abs=1e-8)
    drop = 2 * (exact(at) - exact(model.params))
    ask = {"alpha_ci": 0.01, "method": "wald", "values": [1e6]}
    problem = _bound_check._regression_problem(model, "alpha")
    base = model.neg_ll()
    problem.margins.levels = (base, base + 6.634897 / 2)
    fit = problem.fit(1e6, None)
    assert fit.neg_ll() == pytest.approx(exact(fit.params), abs=1e-8)
    monkeypatch.setattr(
        _bound_check, "rows_error", lambda m, d, at: 9e-5 * (at[0] > 1e5)
    )
    fit = problem.fit(1e6, None)
    assert 2 * (fit.neg_ll() - base) == pytest.approx(drop, abs=1e-3)
    assert drop == pytest.approx(4.8997, abs=1e-3)
    # Where the error could change it there is no telling
    problem.margins.levels = (base, fit.neg_ll() + error)
    with pytest.raises(ValueError, match="has lost its digits"):
        problem.fit(1e6, None)
    check = model.bound_check("alpha", **{**ask, "method": "lr"})
    assert check.status[-1].startswith("inside")
    assert check.drop[-1] == pytest.approx(drop, abs=1e-3)
    # The model's own fit 5 short of its maximum: a better fit it is
    monkeypatch.setattr(model, "neg_ll", lambda: base + 5.0)
    check = model.bound_check("alpha", **ask)
    assert check.status[-1] == "better fit"
    assert check.drop[-1] == pytest.approx(drop - 10.0, abs=1e-3)


def test_issue_2043_the_error_of_a_regressions_windows():
    # Against the windows' exact probabilities, truncated and interval rows
    x = np.array([[3.0, 3.0], [4.0, 5.0], [6.0, 6.0], [2.0, 2.0], [5.0, 7.0]])
    x = np.vstack([x, [[4.5, 4.5], [3.3, 3.3]]])
    Z = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])[:, None]
    model = surv.WeibullPH.fit(x, Z, tl=np.full(7, 1.0), tr=np.full(7, 9.0))
    data = model.data

    def error(alpha):
        theta = np.array([alpha, 1.0, 0.0])
        return _function_check.rows_error(model.model, data, theta)

    def off(alpha):
        # (the rows' windows are exp(-a / alpha) - exp(-b / alpha))
        ends = np.array([(1.0, 9.0)] * 7 + [(4.0, 5.0), (5.0, 7.0)])
        a, b = ends.T
        known = -a / alpha + np.log(-np.expm1(-(b - a) / alpha))
        got = model_log_window(
            model.model, a, b, np.zeros((9, 1)), alpha, 1.0, 0.0
        )
        return np.abs(got - known).sum()

    # It was the error of the difference of two values of ff, above the
    # median too: 1e-5 at an alpha of 0.13, and all of the digits at 0.02
    for alpha in (5.0, 0.4, 0.2, 0.15, 0.13, 0.02, 1e-3):
        assert off(alpha) <= 1e-13 / alpha
        assert error(alpha) < 1e-10
    # A hazard ratio of exp(-800) leaves the windows of the rows with Z = 1
    # no probability in a double. Its log was not known, and is now: that of
    # the ratio and that of the cumulative hazard between the ends
    theta = np.array([5.0, 1.0, -800.0])
    # Z = 1, ranges 1 and 2 long and two known ages, in windows 8 long
    known = np.log(1.0 / 8.0) + np.log(2.0 / 8.0) - 2 * np.log(8.0)
    # Z = 0, at the ages 3, 6 and 4.5, with a rate of 1 / 5
    known -= (2.0 + 5.0 + 3.5) / 5.0
    known -= 3 * np.log(5.0 * -np.expm1(-8.0 / 5.0))
    got = -model.model.neg_ll(data, *theta)
    assert got == pytest.approx(known, abs=1e-10)
    assert _function_check.rows_error(model.model, data, theta) < 1e-10


# -- a likelihood with two peaks ----------------------------------------------

#: 27 lives whose fit has a ``beta`` of 3.3
BY_A_FEW_UNITS = [
    4.781, 3.86, 9.842, 3.304, 3.191, 9.594, 3.286, 4.221, 2.425, 7.05,
    3.849, 6.724, 6.512, 6.527, 6.43, 2.583, 3.695, 6.494, 8.143, 6.088,
    0.59, 7.494, 8.088, 3.559, 2.482, 2.706, 2.011,
]  # fmt: skip
#: 29 lives whose fit runs off to the power law
BY_THE_POWER_LAW = [
    7.513, 0.38, 9.269, 9.128, 1.148, 5.208, 6.694, 6.443, 5.297, 2.083,
    8.106, 3.585, 9.896, 6.848, 7.558, 8.713, 8.232, 6.164, 8.639, 9.397,
    6.326, 5.713, 4.439, 8.723, 2.694, 3.504, 4.712, 7.565, 1.33,
]  # fmt: skip


def _expo_weibull(x):
    # (some of these samples are proven to have no maximum and refused: this
    # is the fit that a bootstrap makes of them, by the power law)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        return surv.ExpoWeibull.fit(x)


def _expo_weibull_neg_ll(x, alpha, beta, mu):
    x = np.array(x)
    z = (x / alpha) ** beta
    log_f = np.log(mu * beta / x * z) - z + (mu - 1) * np.log(-np.expm1(-z))
    return -log_f.sum()


def test_a_value_that_the_far_peak_allows_is_inside():
    # The df at 10.1373 is 0.0026 for a member by the power law too, whose
    # drop is 1.59 where the level allows 1.64. The refits stayed at a beta
    # of 8.6, with a drop of 2.93: "outside"
    model = _expo_weibull(BY_A_FEW_UNITS)
    member = (9.954908614717146, 94.49646339644572, 0.012760128118508433)
    value = surv.ExpoWeibull.df(10.1373, *member)
    drop = _expo_weibull_neg_ll(BY_A_FEW_UNITS, *member) - model.neg_ll()
    assert value == pytest.approx(0.00255419, rel=1e-8)
    assert 2 * drop == pytest.approx(1.5902, abs=1e-3)
    check = model.bound_check(
        10.1373, on="df", alpha_ci=0.1, bound="lower", values=[value]
    )
    assert check.drop[1] == pytest.approx(2 * drop, abs=1e-4)
    assert check.status == ["agrees", "inside, past the bound"], check


def test_a_fit_by_the_power_law_is_refitted_from_far_from_it():
    # No refit from next to the law brought the hazard up to its own upper
    # bound: "refit failed"
    x = np.array(BY_THE_POWER_LAW)
    model = _expo_weibull(x)
    member = (9.715716645776457, 36.90260079370088, 0.04109672270986353)
    assert surv.ExpoWeibull.hf(9.1562, *member) == pytest.approx(1.62)
    # (the drop is measured from the power law itself)
    power = x.size / np.log(x.max() / x).sum()
    law = -(np.log(power / x) + power * np.log(x / x.max())).sum()
    drop = _expo_weibull_neg_ll(x, *member) - law
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = model.bound_check(
            9.1562, on="hf", alpha_ci=0.1, bound="upper", values=[1.62]
        )
    assert check.status == ["agrees", "inside"], check
    assert check.drop[1] == pytest.approx(2 * drop, abs=1e-3)


def test_a_bound_short_of_the_far_peaks_end_is_not_confirmed(monkeypatch):
    # The 95% region of sf(9.18) goes down to 0.0683, by members far from
    # the power law. A bound of 0.10702, where those by the law end, was
    # confirmed: a drop of 3.841, where the best member's is 2.114
    x = [8.647, 9.142, 7.965, 7.824, 9.337, 4.147, 10.21, 3.933, 8.193]
    x += [6.038, 3.104, 1.886, 7.135]
    model = _expo_weibull(x)
    member = (9.556035781238133, 14.540501671984138, 0.13321101704172142)
    assert surv.ExpoWeibull.sf(9.18, *member) == pytest.approx(0.10702)
    logs = np.log(max(x) / np.array(x))
    power = len(x) / logs.sum()
    law = -(np.log(power / np.array(x)) - power * logs).sum()
    drop = 2 * (_expo_weibull_neg_ll(x, *member) - law)
    _plant(monkeypatch, model, "sf", [0.10702])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = model.bound_check(9.18, on="sf", bound="lower", alpha_ci=0.025)
    assert check.drop[0] == pytest.approx(drop, abs=1e-3)
    assert check.status == ["short"], check
