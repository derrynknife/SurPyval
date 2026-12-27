"""A share or an offset whose best value is the end of its range is set
exactly there (``fitters.mle._at_the_ends``): a limited share of 1, a zero
share of 0, an offset at the first failure. The search, on a scale with
the end at infinity, stopped up to 6e-4 short in log-likelihood."""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.univariate.parametric.fitters import mle as mle_module
from surpyval.utils.no_maximum import PASSED_CHECKS, NoFiniteMaximumError


def test_an_offset_exponential_starts_at_the_first_failure():
    """The best offset is the first failure and the best rate one over the
    mean time from it: ``-n (1 + log(mean(x - x1)))``."""
    x = 20 + np.random.default_rng(1).exponential(10.0, 1000)
    m = surv.Exponential.fit(x, offset=True)
    assert m.maximum == "not proven"
    assert m.gamma == x.min()
    assert m.params[0] == pytest.approx(1 / np.mean(x - x.min()), rel=1e-7)
    best = -1000 * (1 + np.log(np.mean(x - x.min())))
    assert -m.neg_ll() == pytest.approx(best, abs=1e-9)


def test_an_offset_gompertz_starts_at_the_first_failure():
    x = 20 + 10 * np.random.default_rng(4).weibull(1.8, 80)
    m = surv.Gompertz.fit(x, offset=True)
    assert m.gamma == x.min()
    assert m.maximum == "not proven"
    beside = [
        m.dist._neg_ll_func(m.surv_data, *m.params, x.min() - d, 0.0, 1.0)
        for d in (1e-9, 1e-6, 1e-3)
    ]
    assert m.neg_ll() <= min(beside)


@pytest.mark.parametrize("family", ["Weibull", "LogNormal", "Exponential"])
def test_a_share_that_is_not_needed_is_exactly_its_end(family):
    """And the fit is then the family's own, with no share."""
    dist = getattr(surv, family)
    ends = 0
    for seed in range(4):
        rng = np.random.default_rng([17, seed])
        x = 10 * rng.weibull(1.0 if family == "Exponential" else 2.0, 80)
        x += 0.01
        end = np.quantile(x, 0.9)
        c = (x > end).astype(int)
        x = np.minimum(x, end)
        plain = dist.fit(x, c=c)
        for option, name, value in (
            ("lfp", "lfp_p", 1.0),
            ("zi", "f0", 0.0),
        ):
            m = dist.fit(x, c=c, **{option: True})
            assert m.maximum == "verified"
            assert m.neg_ll() <= plain.neg_ll() + 1e-6
            if abs(getattr(m, name) - value) > 1e-3:
                continue  # these data have a share of units that never fail
            ends += 1
            assert getattr(m, name) == value
            assert m.neg_ll() == pytest.approx(plain.neg_ll(), abs=1e-6)
            assert m.params == pytest.approx(plain.params, rel=1e-3)
            # held there, it has no spread, and the others have the plain
            # fit's
            cov = m.covariance()
            assert np.all(cov[-1] == 0) and np.all(cov[:, -1] == 0)
            assert cov[:-1, :-1] == pytest.approx(plain.covariance(), rel=1e-2)
    assert ends >= 4


def test_a_zero_share_with_zeros_in_the_data_stays_off_its_end():
    """At a share of 0 a failure at age 0 would have a density, not a
    probability: the likelihood is higher there for an Exponential, but it
    is not what it tends to."""
    rng = np.random.default_rng(9)
    x = rng.exponential(0.02, 400)
    x[:1] = 0.0
    m = surv.Exponential.fit(x, zi=True)
    assert m.f0 == pytest.approx(1 / 400, rel=1e-3)


def test_a_share_inside_its_range_stays_where_it_is():
    rng = np.random.default_rng(5)
    x = 10 * rng.weibull(2.0, 200)
    c = (rng.random(200) < 0.3).astype(int)
    x = np.where(c == 1, 40.0, x)
    m = surv.Weibull.fit(x, c=c, lfp=True)
    assert m.lfp_p == pytest.approx(np.mean(c == 0), abs=0.01)
    assert m.covariance()[-1, -1] > 0


@pytest.mark.parametrize("method", ["wald", "lr"])
def test_bounds_at_the_end_are_those_of_the_plain_fit_or_wider(method):
    rng = np.random.default_rng([8, 0])
    x = 10 * rng.weibull(1.7, 60) + 0.01
    end = np.quantile(x, 0.85)
    c = (x > end).astype(int)
    x = np.minimum(x, end)
    m = surv.Weibull.fit(x, c=c, lfp=True)
    plain = surv.Weibull.fit(x, c=c)
    assert m.lfp_p == 1.0
    low, high = m.cb([5.0], on="sf", method=method).ravel()
    p_low, p_high = plain.cb([5.0], on="sf", method=method).ravel()
    assert low <= p_low + 1e-3 and high >= p_high - 1e-3
    if method == "lr":
        low, high = m.param_cb("lfp_p", method="lr")
        assert 0.7 < low < 1.0 and high == pytest.approx(1.0)
    else:
        # No Wald interval on an edge: said, with what to use instead
        with pytest.warns(RuntimeWarning, match="on the edge"):
            assert np.all(np.isnan(m.param_cb("lfp_p")))


def test_nothing_is_said_of_an_end():
    x = 20 + np.random.default_rng(2).exponential(10.0, 50)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        surv.Exponential.fit(x, offset=True)
        surv.Weibull.fit(x, lfp=True)


def test_a_zero_share_of_0_can_be_the_higher_of_two_peaks():
    """Failed at 4, found failed by 1, failed after 0 and by 3: peaks at
    shape 0.8945 with no zeros, L = -3.861984, and at shape 4.2986 with a
    zero share of 0.3303, L = -3.939062."""
    x = {"xl": [4, -np.inf, 1e-9], "xr": [4, 1, 3]}
    m = surv.Weibull.fit(**x, zi=True)
    assert m.f0 == 0.0
    assert -m.neg_ll() == pytest.approx(-3.861984, abs=1e-6)
    assert m.params[1] == pytest.approx(0.894467, abs=1e-5)


def test_zeros_that_explain_all_but_one_failure_have_no_maximum():
    """An interval from 0 holds the failures at age 0 too. The zero share
    then explains all but the failure at 4, onto which the rest can
    shrink: the likelihood has no upper limit."""
    data = surv.SurpyvalData(xl=[4, -np.inf, 0], xr=[4, 1, 3])
    rising = [
        -surv.Weibull._neg_ll_func(data, 4.0, shape, 0.0, 2 / 3, 1.0)
        for shape in (10.0, 1e3, 1e6, 1e12)
    ]
    assert np.all(np.diff(rising) > 4)
    with pytest.raises(NoFiniteMaximumError, match="a single failure time"):
        surv.Weibull.fit(data, zi=True)


@pytest.mark.parametrize("option", ["lfp", "zi"])
def test_a_share_never_fits_worse_than_none(option):
    rng = np.random.default_rng([62, option == "zi"])
    names = ["Weibull", "LogNormal", "Gamma", "Exponential"]
    at_the_end = 0
    for k in range(24):
        dist = getattr(surv, names[k % 4])
        n = int(rng.integers(6, 16))
        c = rng.choice([0, 1, 2], size=n, p=[0.5, 0.3, 0.2])
        low = rng.integers(1, 20, n).astype(float)
        x = np.c_[low, np.where(c == 2, low + rng.integers(1, 9, n), low)]
        x = x if np.any(c == 2) else low
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                plain = dist.fit(x, c=c)
                m = dist.fit(x, c=c, **{option: True})
            except ValueError:
                continue
        if plain.maximum not in PASSED_CHECKS:
            continue
        assert m.neg_ll() <= plain.neg_ll() + 1e-6
        at_the_end += m.lfp_p == 1.0 if option == "lfp" else m.f0 == 0.0
    assert at_the_end >= 10


def _said(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call(*args, **kwargs)
    return np.ravel(out), " ".join(str(w.message) for w in caught)


def test_a_mean_with_the_share_estimated_at_1_has_no_upper_bound():
    """The mean is infinite at any share below 1, and the data allow some.
    The delta method cannot see that with the share exactly at 1, and gave
    the bounds of a share known to be 1; the likelihood ratio does."""
    x = np.random.default_rng([20261226, 1]).weibull(2.0, 30) * 10
    model = surv.Weibull.fit(x, lfp=True)
    assert model.lfp_p == 1
    plain = surv.Weibull.fit(x)
    for of in (
        lambda m, **kw: m.mean_cb(**kw),
        lambda m, **kw: m.mrl_cb(4.0, **kw),
    ):
        wald, ratio, alone = of(model), of(model, method="lr"), of(plain)
        assert wald[1] == ratio[1] == np.inf
        assert wald[0] == pytest.approx(alone[0], rel=1e-4)
        assert of(model, bound="upper") == np.inf
        lower = of(model, bound="lower")
        assert lower == pytest.approx(of(plain, bound="lower"), rel=1e-4)
        # (past one half a one-sided bound is on the other side)
        assert of(model, bound="lower", alpha_ci=0.6) == np.inf
        assert np.isfinite(of(model, bound="upper", alpha_ci=0.6))


@pytest.mark.parametrize("extra, asked", [("lfp", 0.95), ("zi", 0.05)])
def test_a_quantile_still_warns_of_a_share_estimated_at_its_end(extra, asked):
    x = np.random.default_rng([20261226, 1]).weibull(2.0, 30) * 10
    model = surv.Weibull.fit(x, **{extra: True})
    assert (model.lfp_p, model.f0) == (1, 0)
    for bound in ("two-sided", "lower", "upper"):
        _, text = _said(model.quantile_cb, asked, bound=bound)
        told = "is itself estimated" in text and "cannot say" in text
        # The share failed at 0 can only be larger, which only makes a
        # quantile smaller; the share that can fail only smaller, which
        # only makes it larger
        assert told is (bound != ("upper" if extra == "zi" else "lower"))


#: Every Wald bound, as asked of a model at the ages ``t``. (Not ``cs_cb``:
#: beside the end it depends on where the search happened to stop, 0.02 or
#: 0.89 for the same data.)
_WALD = {
    "cb sf": lambda m, t, side: m.cb(t, on="sf", bound=side),
    "cb ff": lambda m, t, side: m.cb(t, on="ff", bound=side),
    "cb hf": lambda m, t, side: m.cb(t, on="hf", bound=side),
    "cb Hf": lambda m, t, side: m.cb(t, on="Hf", bound=side),
    "quantile_cb": lambda m, t, side: m.quantile_cb([0.1, 0.95], bound=side),
    "mean_cb": lambda m, t, side: m.mean_cb(bound=side),
    "mrl_cb": lambda m, t, side: m.mrl_cb(t, bound=side),
    "rmst_cb": lambda m, t, side: m.rmst_cb(t[0], bound=side),
    "param_cb own": lambda m, t, side: m.param_cb(
        m.dist.parameter_names[0], bound=side
    ),
    "param_cb lfp_p": lambda m, t, side: m.param_cb("lfp_p", bound=side),
    "param_cb f0": lambda m, t, side: m.param_cb("f0", bound=side),
}


@pytest.mark.parametrize("extra", ["lfp", "zi", "lfp zi"])
@pytest.mark.parametrize("family", ["Weibull", "LogNormal", "Exponential"])
def test_no_wald_bound_at_an_end_is_short_in_silence(
    family, extra, monkeypatch
):
    """Against the same fit stopped just beside the end, as the search
    leaves it: no bound is further in, and no warning is lost, unless the
    bound says something for itself."""
    x = np.random.default_rng([20261226, 2]).weibull(2.0, 40) * 10
    c = (x > 13).astype(int)
    x, dist = np.minimum(x, 13), getattr(surv, family)
    options = dict.fromkeys(extra.split(), True)
    at = dist.fit(x, c=c, **options)
    monkeypatch.setattr(
        mle_module, "_at_the_ends", lambda model, fun, search: (search, ())
    )
    # (a proof would take the share to its end too)
    monkeypatch.setattr(
        mle_module,
        "_prove_with_shares",
        lambda model, fun, hess_at, search, on_an_end: (
            search,
            None,
            on_an_end,
        ),
    )
    beside = dist.fit(x, c=c, **options)
    ends = {"lfp": ("lfp_p", 1), "zi": ("f0", 0)}
    for name, end in (ends[option] for option in options):
        assert getattr(at, name) == end
        assert 0 < abs(getattr(beside, name) - end) < 1e-3
    t = [4.0, 12.0]
    for name, bound in _WALD.items():
        if name[9:] in ("lfp_p", "f0") and name[9:] not in [
            ends[option][0] for option in options
        ]:
            continue
        for side in ("lower", "upper"):
            got, told = _said(bound, at, t, side)
            was, told_then = _said(bound, beside, t, side)
            assert told or not told_then, (name, side, told_then)
            if told:
                continue
            assert np.all(np.isfinite(got) | np.isinf(got)), (name, side)
            size = 1e-4 * np.where(np.isinf(was), 0, np.abs(was) + 1e-3)
            if side == "upper":
                assert np.all(got >= was - size), (name, got, was)
            elif name not in ("mean_cb", "mrl_cb"):
                # (the lower bound of a mean was infinite: the mean of the
                # fit beside the end is)
                assert np.all(got <= was + size), (name, got, was)
