"""The Wald bound on a quantile near an estimated share: the share that can
ever fail (``lfp=True``, the cure regressions) or the share failed at 0
(``zi=True``, the zero-inflated regressions) (#2013).

The bound is a single point past the share (``[inf, inf]``, ``[0, 0]``) and
finite, or above 0, just on the other side, whatever the share's own error.
It warns there, and names a bound that follows that error; the likelihood
ratio's says what the number should have been.
"""

import re
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import no_warnings, quietly

WARNS = "The Wald bound on the quantile is not to be trusted"


def _said(func, *args, **kwargs):
    """The result, and the one warning given."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = func(*args, **kwargs)
    messages = [str(w.message) for w in caught]
    assert len(messages) == 1, messages
    assert messages[0].startswith(WARNS)
    assert caught[0].filename == __file__
    return out, messages[0]


@pytest.fixture(scope="module")
def zi_data():
    rng = np.random.default_rng(5)
    return np.r_[np.zeros(5), 10 * rng.weibull(2.0, 45)]


@pytest.fixture(scope="module")
def zi(zi_data):
    # f0 = 0.1, 95% interval 0.0422 to 0.2187
    return sp.Weibull.fit(zi_data, zi=True)


@pytest.fixture(scope="module")
def lfp_data():
    rng = np.random.default_rng(5)
    x = np.r_[10 * rng.weibull(2.0, 70), np.full(30, 50.0)]
    return x, np.r_[np.zeros(70, int), np.ones(30, int)]


@pytest.fixture(scope="module")
def lfp(lfp_data):
    # lfp_p = 0.7, 95% interval 0.603 to 0.782
    return sp.Weibull.fit(*lfp_data, lfp=True)


@pytest.fixture(scope="module")
def zi_regression():
    rng = np.random.default_rng(3)
    Z = rng.integers(0, 2, 200).astype(float).reshape(-1, 1)
    x = 10 * rng.weibull(2.0, 200) * np.exp(0.2 * Z[:, 0])
    return sp.WeibullZeroInflated.fit(
        np.where(rng.random(200) < 0.12, 0.0, x), Z
    )


# -- the four examples of the issue ------------------------------------------


def test_past_the_share_that_can_fail(lfp):
    (low, high), text = _said(lfp.quantile_cb, 0.71)
    assert low == high == np.inf
    assert "95% interval 0.603 to 0.782" in text
    assert "may be infinite" in text and "method='lr'" in text
    lr = quietly(lfp.quantile_cb, 0.71, method="lr")
    assert 10 < lr[0] < 20 and lr[1] == np.inf


def test_just_short_of_the_share_that_can_fail(lfp):
    (_, high), text = _said(lfp.quantile_cb, 0.69)
    assert np.isfinite(high)
    assert "p = [0.69]" in text
    assert quietly(lfp.quantile_cb, 0.69, method="lr")[1] == np.inf


def test_inside_the_mass_at_zero(zi):
    out, text = _said(zi.quantile_cb, 0.09)
    np.testing.assert_array_equal(out, [0.0, 0.0])
    assert "95% interval 0.0422 to 0.219" in text
    assert "may be 0" in text and "method='lr'" in text
    lr = quietly(zi.quantile_cb, 0.09, method="lr")
    np.testing.assert_allclose(lr, [0.0, 2.5661], atol=1e-3)


def test_just_past_the_mass_at_zero(zi):
    (low, _), text = _said(zi.quantile_cb, 0.11)
    assert low > 0
    assert "p = [0.11]" in text
    # (0 to the smallest double: the search is on the log of the quantile)
    assert quietly(zi.quantile_cb, 0.11, method="lr")[0] < 1e-300


# -- each side alone, and where nothing is said ------------------------------


@pytest.mark.parametrize(
    "name, warned, silent, side",
    [
        # the lower bound is wrong past lfp_p or f0, the upper before it
        ("lfp", 0.71, 0.69, "lower"),
        ("lfp", 0.69, 0.71, "upper"),
        ("zi", 0.11, 0.09, "lower"),
        ("zi", 0.09, 0.11, "upper"),
    ],
)
def test_only_the_side_asked_for_counts(request, name, warned, silent, side):
    model = request.getfixturevalue(name)
    share = "lfp_p" if name == "lfp" else "f0"
    other = {"lower": "upper", "upper": "lower"}[side]
    _, text = _said(model.quantile_cb, warned, bound=side)
    limit = model.param_cb(share, bound=other).item()
    assert f"one-sided 95% {other} limit {limit:.3g}" in text
    no_warnings(model.quantile_cb, silent, bound=side)


@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("name", ["lfp", "zi"])
def test_the_range_is_the_shares_own_limits(request, name, alpha_ci, bound):
    model = request.getfixturevalue(name)
    share = "lfp_p" if name == "lfp" else "f0"
    value = getattr(model, share)
    tail = alpha_ci / 2 if bound == "two-sided" else alpha_ci
    low = model.param_cb(share, alpha_ci=tail, bound="lower").item()
    high = model.param_cb(share, alpha_ci=tail, bound="upper").item()
    if name == "lfp" and bound != "upper":
        # (past the Wald limit the likelihood-ratio one ends the range)
        lr = model.param_cb(share, alpha_ci=tail, bound="upper", method="lr")
        assert high < lr.item() < high + 0.02
        high = lr.item()
    if bound == "lower":
        low = value
    if bound == "upper":
        high = value
    kw = {"alpha_ci": alpha_ci, "bound": bound}
    no_warnings(model.quantile_cb, [low - 1e-3, high + 1e-3], **kw)
    p = [low - 1e-3, low + 1e-3, high - 1e-3, high + 1e-3]
    _, text = _said(model.quantile_cb, p, **kw)
    assert f"at p = [{p[1]:.6g}, {p[2]:.6g}], estimate" in text


def test_a_share_held_fixed_has_no_error(zi_data):
    model = sp.Weibull.fit(zi_data, zi=True, fixed={"f0": 0.1})
    no_warnings(model.quantile_cb, [0.09, 0.1, 0.11])


def test_a_model_with_no_share_says_nothing(zi_data):
    model = sp.Weibull.fit(zi_data[5:])
    no_warnings(model.quantile_cb, [0.01, 0.5, 0.99])


def test_both_shares_are_one_warning():
    rng = np.random.default_rng(5)
    x = np.r_[np.zeros(8), 10 * rng.weibull(2.0, 60), np.full(20, 50.0)]
    c = np.r_[np.zeros(68, int), np.ones(20, int)]
    model = sp.Weibull.fit(x, c, zi=True, lfp=True)
    p = [model.f0 - 0.01, 0.4, model.lfp_p + 0.01]
    out, text = _said(model.quantile_cb, p)
    np.testing.assert_array_equal(out[[0, 2]], [[0, 0], [np.inf, np.inf]])
    assert "can ever fail" in text and "failed at 0" in text


def test_a_share_at_its_bound_is_said_to_be():
    # every unit fails: lfp_p runs to 1, and its Wald interval is 0 to 1
    x = sp.Weibull.random(30, 10, 2, random_state=1)
    model = sp.Weibull.fit(x, lfp=True)
    _, text = _said(model.quantile_cb, 0.95)
    assert "at its bound of 1" in text and "cannot say" in text


# -- a follow-up that ends before the curve levels off -----------------------


@pytest.fixture(scope="module")
def short_data():
    # 30% can ever fail, and the follow-up ends at the scale of the life
    rng = np.random.default_rng([2, 300, 30, 10])
    life = 10 * rng.weibull(2.0, 300)
    fails = (rng.random(300) < 0.3) & (life < 10)
    return np.where(fails, life, 10.0), np.where(fails, 0, 1)


@pytest.mark.parametrize("bound", ["two-sided", "lower"])
@pytest.mark.parametrize("alpha_ci", [0.2, 0.05, 0.01])
@pytest.mark.parametrize("hr", [1.0, 1.5])
def test_a_short_follow_up_warns_where_the_quantile_may_be_finite(
    short_data, hr, alpha_ci, bound
):
    # At 95% lfp_p = 0.232 is 0.146 to 0.348, and by likelihood ratio 0.166
    # to 1. Past the Wald limit the bound is infinite; the call warns where
    # the likelihood-ratio bound's lower end is not.
    model = sp.Weibull.fit(*short_data, lfp=True, hr=hr)
    kw = {"alpha_ci": alpha_ci, "bound": bound}
    warned = []
    for p in (0.4, 0.5, 0.95):
        assert p > 1 - (1 - model.param_cb("lfp_p", alpha_ci)[1]) ** hr
        lr = np.ravel(quietly(model.quantile_cb, p, method="lr", **kw))
        warned.append(bool(np.isfinite(lr[0])))
        if warned[-1]:
            out, text = _said(model.quantile_cb, p, **kw)
            assert (
                "but by likelihood ratio up to" in text
                and "method='lr'" in text
            )
        else:
            out = no_warnings(model.quantile_cb, p, **kw)
        assert np.all(np.isinf(out))
        no_warnings(model.quantile_cb, p, alpha_ci=alpha_ci, bound="upper")
    # (at 80% the limit is 0.416, or 0.304 one-sided: past it, quiet)
    assert warned[0] if alpha_ci < 0.2 else not warned[2]


def test_a_levelled_curve_is_quiet_past_the_likelihood_ratio_limit(lfp):
    limit = lfp.param_cb("lfp_p", method="lr")[1]
    no_warnings(lfp.quantile_cb, [limit + 1e-3, 0.95])
    _, text = _said(lfp.quantile_cb, [limit - 1e-4, 0.95])
    assert f"but by likelihood ratio up to {limit:.3g}" in text


def test_a_fit_with_no_likelihood_ratio_limit_warns_past_the_share(
    short_data, lfp
):
    weighted = sp.Weibull.fit(*short_data, lfp=True, w=np.ones(300))
    _, text = _said(weighted.quantile_cb, 0.5)
    assert "may be within its own error" in text
    assert "no confirmed likelihood-ratio limit" in text
    assert "method='bootstrap'" in text
    _, text = _said(sp.from_dict(lfp.to_dict()).quantile_cb, 0.95)
    assert "may be within its own error" in text and "method=" not in text


@pytest.mark.parametrize("fault", ["raises", "nan", "warns"])
def test_a_failed_search_warns_past_the_share(lfp, monkeypatch, fault):
    # (0.95 is quiet with the search as it is)
    def planted(*args, **kwargs):
        if fault == "raises":
            raise RuntimeError("planted")
        if fault == "warns":
            warnings.warn("planted", RuntimeWarning, stacklevel=2)
        return np.array([np.nan if fault == "nan" else 0.8])

    no_warnings(lfp.quantile_cb, 0.95)
    monkeypatch.setattr(lfp, "param_cb", planted)
    _, text = _said(lfp.quantile_cb, 0.95)
    assert "planted" not in text
    assert "no confirmed likelihood-ratio limit" in text


def test_the_search_runs_once_and_only_where_it_decides(lfp, monkeypatch):
    calls = []
    own = lfp.param_cb

    def counted(*args, **kwargs):
        calls.append(kwargs)
        return own(*args, **kwargs)

    high = own("lfp_p")[1]
    monkeypatch.setattr(lfp, "param_cb", counted)
    quietly(lfp.quantile_cb, [0.1, 0.71, high - 1e-6])
    quietly(lfp.quantile_cb, [0.1, 0.95], bound="upper")
    assert not calls
    # (1.5 is outside (0, 1): the others are bounded in a call of their own)
    quietly(lfp.quantile_cb, [0.1, 0.71, 0.9, 0.95, 1.5])
    assert len(calls) == 1


# -- a hazard ratio ----------------------------------------------------------


@pytest.mark.parametrize("name, share", [("zi", "f0"), ("lfp", "lfp_p")])
def test_a_hazard_ratio_moves_the_share(name, share, zi_data, lfp_data):
    hr = 2.0
    x, c = (zi_data, None) if name == "zi" else lfp_data
    model = sp.Weibull.fit(x, c, hr=hr, **{name: True})
    own = getattr(model, share)
    at_hr = 1 - (1 - own) ** hr
    low, high = 1 - (1 - model.param_cb(share)) ** hr
    _, text = _said(model.quantile_cb, at_hr - 0.005)
    assert f"estimate {at_hr:.3g}, 95% interval {low:.3g} to {high:.3g}" in (
        text
    )
    assert "hazard ratio 2" in text and "method='lr'" in text
    no_warnings(model.quantile_cb, [low - 1e-3, high + 1e-3])
    quietly(model.quantile_cb, at_hr - 0.005, method="lr")


# -- the regressions ---------------------------------------------------------


def test_a_zero_inflated_regression_reads_the_rows_share(zi_regression):
    model = zi_regression
    rows = np.array([[0.0], [1.0]])
    f0 = model.doa_probability(rows)
    band = model.cb([0.0, 0.0], rows, on="ff")
    for row, share, (low, high) in zip(rows, f0, band):
        out, text = _said(model.quantile_cb, share - 1e-3, row)
        np.testing.assert_array_equal(np.ravel(out), [0.0, 0.0])
        assert f"95% interval {low:.3g} to {high:.3g}" in text
        assert "method='bootstrap'" in text and "'lr'" not in text
        no_warnings(model.quantile_cb, [low - 1e-3, high + 1e-3], row)
        no_warnings(model.quantile_cb, share + 1e-3, row, bound="upper")
        no_warnings(model.quantile_cb, share - 1e-3, row, bound="lower")
    # one warning a call, with each row's own numbers
    _, text = _said(model.quantile_cb, f0, rows)
    assert text.count("95% interval") == 2


def test_the_bootstrap_named_follows_the_share(zi_regression):
    p = float(zi_regression.doa_probability([1.0])) - 5e-3
    _, text = _said(zi_regression.quantile_cb, p, [1.0], bound="upper")
    method = re.search(r"method='(\w+)'", text).group(1)
    out = quietly(
        zi_regression.quantile_cb,
        p,
        [1.0],
        bound="upper",
        method=method,
        n_boot=50,
        random_state=1,
    )
    assert np.ravel(out)[0] > 0


def test_robust_bounds_name_what_to_leave_out(zi_regression):
    p = float(zi_regression.doa_probability([1.0])) - 5e-3
    _, text = _said(zi_regression.quantile_cb, p, [1.0], robust=True)
    assert "method='bootstrap' (without robust= and cluster=)" in text


@pytest.mark.parametrize(
    "name", ["WeibullMixtureCure", "WeibullPromotionTimeCure"]
)
def test_a_cure_regression_short_of_its_share(name):
    # (past the share its Wald bound is infinite, as the estimate is)
    rng = np.random.default_rng(3)
    Z = rng.integers(0, 2, 200).astype(float).reshape(-1, 1)
    life = 10 * rng.weibull(2.0, 200) * np.exp(0.2 * Z[:, 0])
    x = np.where(rng.random(200) < 0.4, 40.0, np.minimum(life, 40.0))
    model = getattr(sp, name).fit(x, Z, c=(x >= 40).astype(int))
    share = float(model.susceptible_probability([1.0]))
    low = model.cb(1e5, [1.0], on="ff")[..., 0].item()
    out, text = _said(model.quantile_cb, share - 0.01, [1.0])
    assert np.isfinite(out).all()
    assert "can ever fail" in text and "method='bootstrap'" in text
    no_warnings(model.quantile_cb, low - 1e-3, [1.0])
    no_warnings(model.quantile_cb, share - 0.01, [1.0], bound="lower")
    out, text = _said(model.quantile_cb, share + 0.01, [1.0])
    assert np.isposinf(out).all() and "can ever fail" in text
    out = no_warnings(model.quantile_cb, share + 0.12, [1.0])
    assert np.isposinf(out).all()


# -- what is named, where the fit offers less --------------------------------


def test_a_weighted_fit_names_its_bootstrap(zi_data):
    model = sp.Weibull.fit(zi_data, zi=True, w=np.linspace(0.5, 1.5, 50))
    p = model.f0 - 2e-3
    _, text = _said(model.quantile_cb, p)
    assert "method='bootstrap'" in text and "'lr'" not in text
    quietly(
        model.quantile_cb, p, method="bootstrap", n_boot=20, random_state=1
    )


def test_a_model_without_its_data_names_none(zi, zi_regression):
    restored = sp.from_dict(zi.to_dict())
    _, text = _said(restored.quantile_cb, 0.09)
    assert "method=" not in text
    p = float(zi_regression.doa_probability([1.0])) - 5e-3
    restored = sp.from_dict(zi_regression.to_dict())
    _, text = _said(restored.quantile_cb, p, [1.0])
    assert "method=" not in text


@pytest.mark.filterwarnings("ignore")
def test_issue_2043_an_unbounded_offset_fit_names_what_it_takes():
    # A shape below 1: the likelihood is unbounded at the first failure
    x = 5 + 10 * np.random.default_rng(1).weibull(0.6, 12)
    x, c = np.r_[x, np.full(5, x.max())], np.r_[np.zeros(12), np.ones(5)]
    fit = sp.Weibull.fit(x, c=c, offset=True, lfp=True)
    assert fit.maximum == "no finite maximum"
    p = 0.98 * fit.lfp_p
    with pytest.raises(ValueError, match="unbounded"):
        fit.quantile_cb(p, method="lr")
    # The Wald bound has no maximum to come from (``utils.wald_maximum``)
    with pytest.warns(UserWarning, match="no finite maximum") as caught:
        assert np.isnan(fit.quantile_cb(p)).all()
    said = [str(w.message) for w in caught]
    assert len(said) == 1
    assert "Use method='lr'" not in said[0]
    assert "fixed={'gamma': value}" in said[0]
    # That fit takes it
    held = sp.Weibull.fit(x, c=c, offset=True, lfp=True, fixed={"gamma": 4.9})
    assert held.quantile_cb(0.9, method="lr")[0] > 5
    with pytest.warns(UserWarning, match=WARNS) as caught:
        held.quantile_cb(0.9)
    assert "Use method='lr'" in str(caught[-1].message)


def test_issue_2043_choosing_the_advice_does_not_warn_of_itself():
    x = 10 + 20 * np.random.default_rng(1).weibull(0.8, 40)
    x, c = np.r_[x, np.full(25, x.max() + 5)], np.r_[np.zeros(40), np.ones(25)]
    fit = quietly(sp.Weibull.fit, x, c=c, offset=True, lfp=True)
    assert fit.maximum == "no finite maximum"
    with pytest.warns(UserWarning, match="no finite maximum") as caught:
        assert np.isnan(fit.quantile_cb(0.999 * fit.lfp_p)).all()
    assert len(caught) == 1
    assert not any("All-NaN" in str(w.message) for w in caught)
