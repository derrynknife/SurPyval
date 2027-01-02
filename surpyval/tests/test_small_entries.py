"""Small faults in what the bounds answer and say (#2043): a ``nan`` end
where there is one, a refused name of a function, advice given before a
refusal, a method listed that the data rule out, and warnings of refits
that no bound given is read from."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.recurrent import PanelCountMCF
from surpyval.univariate.parametric import _exact

X = np.arange(1.0, 13)
FEW = "bootstrap refits are few"


def said(call):
    """The result of ``call`` and the text of each warning it gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call()
    return out, [str(w.message) for w in caught]


# -- Uniform with an end fixed ----------------------------------------------
@pytest.mark.parametrize("name, fixed", [("b", {"a": 0.0}), ("a", {"b": 13})])
def test_the_lr_bound_of_a_uniforms_end_with_the_other_fixed(name, fixed):
    model = surv.Uniform.fit(X, fixed=fixed)
    # The region of (b - a)^-12 on 12 lives, out from the last (first) one
    # (the fit's width is a little over the 12 of the greatest likelihood)
    a, b = model.params
    width = (b - a) * np.exp(3.841458820694124 / 24)
    ends = [12.0, width] if name == "b" else [13 - width, 1.0]
    out, warned = said(lambda: model.param_cb(name, method="lr"))
    np.testing.assert_allclose(out, ends, rtol=2e-5)
    assert not warned
    # (the inner end is the life itself)
    assert out[0 if name == "b" else 1] == (12.0 if name == "b" else 1.0)
    for k, bound in enumerate(("lower", "upper")):
        one = model.param_cb(name, method="lr", bound=bound, alpha_ci=0.025)
        assert one.shape == (1,) and np.isfinite(one).all()
        two = model.param_cb(name, method="lr", alpha_ci=0.05)
        np.testing.assert_allclose(one[0], two[k], rtol=1e-9)
        half = model.param_cb(name, method="lr", bound=bound, alpha_ci=0.5)
        assert half[0] == model.params[model.param_map[name]]


@pytest.mark.parametrize(
    "tl, tr", [(None, 20.0), (0.5, None), (0.5, 14.5), (None, 13.0)]
)
def test_the_same_with_the_lives_truncated(tl, tr):
    # Against the likelihood itself, on a fine grid out from the last life
    window = {k: v for k, v in (("tl", tl), ("tr", tr)) if v is not None}
    model = surv.Uniform.fit(X, fixed={"a": 0.0}, **window)
    out, warned = said(lambda: model.param_cb("b", method="lr"))
    low, top = tl or 0.0, tr or np.inf
    b = np.r_[np.linspace(12, 20, 80001), 1e6]
    drop = 24 * np.log(
        (np.minimum(b, top) - low) / (min(model.params[1], top) - low)
    )
    inside = b[drop <= 3.841458820694124]
    assert out[0] == 12.0 and not warned
    if inside[-1] == 1e6:  # (level past the window)
        assert out[1] == np.inf
    else:
        assert inside[-1] <= out[1] < inside[-1] + 1.1e-4


# -- names, and what is said before a refusal -------------------------------
def test_coverage_check_takes_the_other_names_of_sf_and_ff():
    model = surv.Weibull.fit(X)
    for name, on in (("R", "sf"), ("F", "ff")):
        a, b = (
            model.coverage_check([5.0], on=k, n_sim=3, random_state=1)
            for k in (name, on)
        )
        assert a.on == b.on == on
        np.testing.assert_array_equal(a.coverage, b.coverage)
    reg = surv.WeibullPH.fit(X, np.arange(12.0) % 2)
    a = reg.coverage_check([5.0], [1.0], on="F", n_sim=3, random_state=1)
    assert a.on == "ff"


@pytest.mark.parametrize("name", ["plot", "get_plot_data"])
def test_a_wrong_heuristic_is_refused_before_the_warning_past_99(name):
    model = surv.Weibull.fit(X)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="'heuristic' must be one of"):
            getattr(model, name)(heuristic="nope", alpha_ci=0.001, method="lr")


# -- 'exact' among the methods a refusal lists ------------------------------
@pytest.mark.parametrize(
    "dist, c",
    [
        (surv.Exponential, 1),
        (surv.Exponential, -1),
        (surv.Rayleigh, 1),
        (surv.Weibull, 1),
        (surv.Gumbel, 1),
        (surv.Normal, 1),
        (surv.Poisson, 1),
    ],
)
def test_exact_is_listed_only_where_the_data_allow_it(dist, c):
    name = dist.parameter_names[0]
    for codes, listed in ((np.zeros(12, int), True), ([0, c] * 6, False)):
        model = dist.fit(X, c=codes)
        with pytest.raises(ValueError) as e:
            model.param_cb(name, method="nonsense")
        offered = str(e.value).partition("; got")[0]
        assert ("offers" in str(e.value)) and ("'exact'" in offered) == listed
        assert _exact.data_allow(model) == listed
        if listed:
            assert np.isfinite(model.param_cb(name, method="exact")).all()
        else:
            # (asked for by name, it says why the data do not)
            with pytest.raises(ValueError, match="for these data: "):
                model.param_cb(name, method="exact")


# -- warnings of the bootstrap's refits -------------------------------------
@pytest.fixture(scope="module")
def panel():
    x = [2, 5, 9, 3, 8, 4, 6, 10, 3, 7]
    n = [1, 0, 2, 1, 2, 0, 2, 1, 0, 1]
    return PanelCountMCF.fit(x, n, i=[1, 1, 1, 2, 2, 3, 3, 3, 4, 4])


@pytest.mark.parametrize("interp", ["step", "linear"])
def test_panel_count_warns_of_few_refits_only_of_a_bound_it_gives(
    panel, interp
):
    def at(x):
        return said(
            lambda: panel.mcf_cb(
                x, interp=interp, alpha_ci=0.01, n_boot=200, random_state=1
            )
        )

    for x in ([20], [-1.0], []):
        out, warned = at(x)
        assert np.isnan(out).all() and not warned
    for x in ([5], [6.5], [10]):
        out, warned = at(x)
        assert np.isfinite(out).all()
        assert len(warned) == 1 and FEW in warned[0]
    # (with one it gives, a time past the data changes neither)
    both, warned = at([20, 5])
    np.testing.assert_array_equal(both[1], at([5])[0][0])
    assert len(warned) == 1


def test_cs_cb_warns_of_few_refits_only_of_a_bound_it_gives():
    model = surv.KaplanMeier.fit(X, c=[0, 1] * 6)

    def at(x, given):
        out, warned = said(
            lambda: model.cs_cb(
                x,
                given,
                method="bootstrap",
                n_boot=200,
                alpha_ci=0.01,
                random_state=1,
            )
        )
        return out, [w for w in warned if FEW in w or "kept refits" in w]

    for x, given in ((1.0, 13.0), (20.0, 2.0)):
        out, warned = at(x, given)
        assert np.isnan(out).all() and not warned
    alone, warned = at(3.0, 2.0)
    assert np.isfinite(alone).all() and len(warned) == 1
    both, warned = at([20.0, 3.0], 2.0)
    np.testing.assert_array_equal(both[1], alone)
    assert np.isnan(both[0]).all() and len(warned) == 1


@pytest.mark.parametrize("dist", [surv.CoxPH, surv.IntervalCoxPH])
def test_a_repeated_seed_says_the_same_of_its_refits(dist):
    x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7]]
    x += [[1, 4], [2, 6], [5, 9]]
    c = [2, 2, 2, 2, 2, 0, 1, 2, 2, 2]
    model = dist.fit(x, [0] * 5 + [1] * 5, c=c)

    def call():
        return model.param_cb(
            "coef_0", method="bootstrap", n_boot=20, random_state=1
        )

    first, warned = said(call)
    again, repeated = said(call)
    np.testing.assert_array_equal(first, again)
    assert warned == repeated
    assert any("bootstrap refits did not reach" in w for w in warned)
