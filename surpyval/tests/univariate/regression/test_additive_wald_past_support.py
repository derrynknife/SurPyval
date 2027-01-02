"""Bounds and averages of an additive hazards model that take in a negative
failure rate, where the model is not a distribution, say so: the Wald
``cb``, ``quantile_cb``, ``rmst_cb``, ``cs_cb``, ``rmst``, ``rmst_diff`` and
``cb_tvc`` (#1987), whose numbers do not move, and the curves of
``direct_adjustment``, which are ``nan`` there (#2007)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import no_warnings, quietly
from surpyval.tests.conformance.registry import CASE_BY_NAME

X = 4.0
ONS = ["sf", "ff", "Hf", "hf", "df"]
CALLS = {
    **{
        f"cb-{on}": (lambda m, Z, on=on, **k: m.cb(X, Z, on, **k))
        for on in ONS
    },
    "quantile_cb": lambda m, Z, **k: m.quantile_cb(0.5, Z, **k),
    "rmst_cb": lambda m, Z, **k: m.rmst_cb(X, Z, **k),
    "cs_cb": lambda m, Z, **k: m.cs_cb(X, 1.0, Z, **k),
}


def _fit(fitter, **kwargs):
    return quietly(fitter.fit, **CASE_BY_NAME["NormalAH"].data(), **kwargs)


@pytest.fixture(scope="module")
def centred():
    return _fit(sp.NormalAH, center=True)


def _said(call, *args, **kwargs):
    """The one warning of the call, with what it returned."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call(*args, **kwargs)
    assert len(caught) == 1, [str(w.message) for w in caught]
    assert caught[0].category is RuntimeWarning
    assert caught[0].filename == __file__
    return str(caught[0].message), out


def _q(model, Z, alpha_ci, sided=2):
    """The lower end of the interval of ``beta'(Z - center)``, the least
    hazard of a baseline whose own falls to 0, by hand."""
    from scipy.stats import norm

    params, center, cov = model._wald_state(False, None, "wald")
    k = model.k_dist
    z = np.atleast_2d(Z) - (0 if center is None else center)
    se = np.sqrt(np.einsum("ri,ij,rj->r", z, cov[k:, k:], z))
    return z @ params[k:] - norm.isf(alpha_ci / sided) * se


@pytest.mark.parametrize("name", CALLS)
def test_a_wald_bound_that_can_reach_a_negative_hazard_warns(centred, name):
    # (one row, whose own hazard is just above 0 at the estimate)
    row = [0.0, 1.8]
    assert _q(centred, row, 0.05) < 0
    said, _ = _said(CALLS[name], centred, row)
    method = name.split("-")[0]
    assert said.startswith(f"{method}(method='wald'): at 1 of the 1 covariate")
    assert "h_0(x) + beta'(Z - center) is negative" in said
    assert "not a distribution" in said and "approximate" in said
    assert "method='bootstrap'" in said


# (rmst_cb asks from 0 on, not from -inf: test_additive_small_findings)
@pytest.mark.parametrize("name", [k for k in CALLS if k != "rmst_cb"])
@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_it_counts_the_rows_at_the_level_asked(centred, name, bound):
    # rows from a protective one to a harmful one
    Z = np.column_stack([np.zeros(7), np.linspace(1.6, 4.0, 7)])
    counts = []
    for alpha_ci in (0.01, 0.5):
        low = _q(centred, Z, alpha_ci, 2 if bound == "two-sided" else 1)
        estimate = quietly(CALLS[name], centred, Z, alpha_ci=alpha_ci)
        known = ~np.isnan(np.reshape(estimate, (7, -1))).any(axis=1)
        counts.append(int(((low < 0) & known).sum()))
        said = " ".join(
            str(w.message)
            for w in _all(
                CALLS[name], centred, Z, alpha_ci=alpha_ci, bound=bound
            )
            if "can reach parameters" in str(w.message)
        )
        assert said.count("covariate rows") == 1
        assert f"at {counts[-1]} of the 7 covariate rows" in said
    assert counts[0] > counts[1] > 0


def _all(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call(*args, **kwargs)
    return caught


def test_one_warning_for_one_row_at_many_times(centred):
    said, out = _said(centred.cb, [2.0, 4.0, 6.0], [0.0, 1.8])
    assert out.shape == (3, 2)
    assert "at 1 of the 1 covariate rows" in said
    said, out = _said(centred.quantile_cb, [0.2, 0.5, 0.8], [0.0, 1.8])
    assert out.shape == (3, 2)
    assert "at 1 of the 1 covariate rows" in said


@pytest.mark.parametrize("name", CALLS)
def test_the_covariate_means_of_a_centred_fit_are_silent(name):
    # Z.mean(axis=0) can differ from the centre in the last bit: the
    # interval of beta'(Z - center) is then about 1e-16 wide, not below 0
    below = 0
    for seed in range(6):
        rng = np.random.default_rng(seed)
        Z = np.column_stack([rng.integers(0, 2, 40), rng.normal(60, 10, 40)])
        x = 10 * rng.weibull(2, 40)
        model = quietly(sp.WeibullAH.fit, x=x, Z=Z, center=True)
        row = Z.mean(axis=0)
        below += np.any(row != model.center)
        assert not [
            w
            for w in _all(CALLS[name], model, row)
            if "can reach" in str(w.message)
        ]
    assert below > 0


def test_a_missing_time_hides_no_warning(centred):
    said, out = _said(centred.cb, [np.nan, 4.0], [0.0, 1.8])
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()
    assert "at 1 of the 1 covariate rows" in said


@pytest.fixture(scope="module")
def harmful():
    """An additive effect far above 0: 300 lives, a hazard of 0.05 plus
    0.2 at a covariate of 1."""
    rng = np.random.default_rng(5)
    z = np.repeat([0.0, 1.0], 150)
    x = rng.exponential(1 / (0.05 + 0.2 * z))
    return {
        f: quietly(f.fit, x=x, Z=z[:, None])
        for f in (sp.WeibullAH, sp.ExponentialAH, sp.GammaAH)
    }


@pytest.mark.parametrize("name", CALLS)
@pytest.mark.parametrize(
    "fitter",
    [sp.WeibullAH, sp.ExponentialAH, sp.GammaAH],
    ids=lambda f: f.name,
)
def test_an_ordinary_row_is_silent(harmful, fitter, name):
    for row in ([0.0], [1.0]):
        no_warnings(CALLS[name], harmful[fitter], row)


@pytest.mark.parametrize(
    "name", ["cb-sf", "cb-hf", "quantile_cb", "rmst_cb", "cs_cb"]
)
def test_no_other_model_or_method_says_it(centred, name):
    Z = [0.0, 1.8]
    others = _all(
        CALLS[name], centred, Z, method="bootstrap", n_boot=5, random_state=1
    )
    assert not [w for w in others if "can reach" in str(w.message)]
    no_warnings(CALLS[name], _fit(sp.NormalPH), Z)


def test_an_unknown_least_hazard_is_taken_as_0():
    model = _fit(sp.AH(sp.ExpoWeibull), center=True)
    said, _ = _said(model.cb, X, [0.0, 1.8])
    assert "may be negative at some times" in said


@pytest.mark.parametrize("name", CALLS)
def test_the_warning_moves_no_bound(centred, name, monkeypatch):
    Z = CASE_BY_NAME["NormalAH"].data()["Z"]
    with_it = quietly(CALLS[name], centred, Z)
    monkeypatch.setattr(
        type(centred), "_warn_wald_past_support", lambda *a, **k: None
    )
    np.testing.assert_array_equal(quietly(CALLS[name], centred, Z), with_it)


# ---------------------------------------------------------------------------
# rmst and rmst_diff, whose interval is the Wald one alone
# ---------------------------------------------------------------------------

ROW, SAFE = [0.0, 1.8], [0.0, 4.0]


def test_rmst_warns_as_rmst_cb_does(centred):
    # The same rows, and the same interval as rmst_cb's; the text names
    # calls that exist (rmst has no method=).
    assert _q(centred, ROW, 0.05) < 0 < _q(centred, SAFE, 0.5)
    said, out = _said(centred.rmst, X, ROW)
    assert said.startswith("rmst: at 1 of the 1 covariate rows")
    assert "compare it with rmst_cb(method='bootstrap')" in said
    bound = quietly(centred.rmst_cb, X, ROW)
    np.testing.assert_array_equal([out["lower"], out["upper"]], bound)
    # (rows given again are counted once, and the one that is safe is not)
    said, _ = _said(centred.rmst, X, [ROW, SAFE, ROW], alpha_ci=0.5)
    assert said.startswith("rmst: at 1 of the 2 covariate rows")


def test_rmst_diff_counts_the_two_rows(centred):
    for a, b, k, n in ((ROW, SAFE, 1, 2), (SAFE, ROW, 1, 2), (ROW, ROW, 1, 1)):
        said, _ = _said(centred.rmst_diff, X, a, b, alpha_ci=0.5)
        assert said.startswith(f"rmst_diff: at {k} of the {n} covariate rows")
        assert "each row's own with rmst_cb(method='bootstrap')" in said
    no_warnings(centred.rmst_diff, X, SAFE, [0.0, 3.9], alpha_ci=0.5)


def test_rmst_and_rmst_diff_with_no_interval_say_only_that(centred):
    # At the estimate itself the hazard of this row is negative: the
    # result is nan, with the one warning of that.
    low = [0.0, 1.0]
    for call in (
        lambda: centred.rmst(X, low),
        lambda: centred.rmst_diff(X, low, ROW),
    ):
        said, out = _said(call)
        assert np.isnan(out["lower"]) and np.isnan(out["upper"])
        assert "can reach" not in said


@pytest.mark.parametrize(
    "fitter",
    [sp.WeibullAH, sp.ExponentialAH, sp.GammaAH],
    ids=lambda f: f.name,
)
def test_rmst_and_rmst_diff_are_silent_at_ordinary_rows(harmful, fitter):
    no_warnings(harmful[fitter].rmst, X, [1.0])
    no_warnings(harmful[fitter].rmst_diff, X, [0.0], [1.0])


def test_rmst_and_rmst_diff_of_another_family_are_silent():
    model = _fit(sp.NormalPH)
    no_warnings(model.rmst, X, ROW)
    no_warnings(model.rmst_diff, X, ROW, SAFE)


def test_rmst_of_a_fit_with_no_covariance_says_so_once():
    # (the check is not asked where there is no interval, so the covariance
    # is not worked out, and warned of, a second time)
    model = quietly(sp.WeibullAH.fit, x=[1, 2, 3], Z=[[0], [0], [1]])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = model.rmst(2.0, [0.0])
    assert np.isnan(out["lower"]) and np.isnan(out["upper"])
    (said,) = [str(w.message) for w in caught]
    assert "information matrix could not be evaluated" in said


def test_the_life_at_a_row_warns_once(centred):
    said, _ = _said(centred.at(ROW).rmst, X)
    assert said.startswith("rmst: at 1 of the 1 covariate rows")


def test_the_warning_moves_neither_rmst_nor_rmst_diff(centred, monkeypatch):
    calls = [
        lambda: centred.rmst(X, [ROW, SAFE, ROW]),
        lambda: centred.rmst_diff(X, ROW, SAFE),
    ]
    with_it = [quietly(call) for call in calls]
    monkeypatch.setattr(
        type(centred), "_warn_wald_past_support", lambda *a, **k: None
    )
    for call, out in zip(calls, with_it):
        np.testing.assert_equal(quietly(call), out)


# -- along a covariate path --------------------------------------------------


@pytest.fixture(scope="module")
def protective():
    """200 lives of a rising hazard, ``0.04 t / 50 + 0.05 z``."""
    rng = np.random.default_rng(5)
    z = rng.uniform(0, 1, 200)
    b = 0.05 * z
    x = 50 * (np.sqrt(b**2 + 0.04 * rng.exponential(size=200)) - b)
    return quietly(sp.WeibullAH.fit, x=x, Z=z[:, None])


def _least(model, t, z, draws=5000):
    """The least hazard over the times ``t`` at the covariates ``z`` in
    each of ``draws`` draws of a WeibullAH's parameters."""
    params, _, cov = model._wald_state(False, None, "wald")
    rng = np.random.default_rng(5)
    a, k, beta = rng.multivariate_normal(params, cov, draws).T[..., None]
    return np.min(k / a * (t / a) ** (k - 1) + beta * z, axis=1)


def test_a_path_is_checked_at_the_times_each_row_is_in_force(protective):
    # The protective row is in force from 8 on, where the hazard is above 0
    # at every draw of the parameters, though its least over all times is
    # not: the check of the bounds at a row would warn.
    assert _q(protective, [-0.5], 0.05) < 0
    t = np.linspace(8, 12, 41)
    assert _least(protective, t, -0.5).min() > 0
    late = dict(Z=[[0.0], [-0.5]], xl=[0.0, 8.0])
    no_warnings(protective.cb_tvc, [12.0], **late)
    # In force from 0.5 on it is negative at some of them. A time before the
    # row takes effect is not counted, one after it has gone is
    early = dict(Z=[[0.0], [-0.5], [0.0]], xl=[0.0, 0.5, 3.0])
    assert np.mean(_least(protective, np.linspace(0.5, 3, 26), -0.5) < 0) > 0.1
    said, out = _said(protective.cb_tvc, [0.4, 2.0, 12.0], **early)
    assert np.isfinite(out).all()
    assert said.startswith("cb_tvc(method='wald'): at 2 of the 3 times")
    assert "h_0(t) + beta'Z(t) is negative" in said
    assert "method='bootstrap'" in said


def test_a_continuous_path_is_checked_along_its_way(protective):
    down = sp.CovariatePath.from_points([0, 0.5, 2, 3], [0.0, -0.5, -0.5, 0.0])
    said, _ = _said(protective.cb_tvc, [-1.0, 12.0], down)
    assert "at 1 of the 2 times" in said
    late = sp.CovariatePath.from_points([0, 8, 9, 20], [0.0, 0.0, -0.5, -0.5])
    no_warnings(protective.cb_tvc, [0.2, 12.0], late)


def test_a_path_from_a_given_age_is_checked_from_there(protective):
    early = dict(Z=[[0.0], [-0.5], [0.0]], xl=[0.0, 0.5, 3.0])
    said, _ = _said(protective.cb_tvc, [1.0, 12.0], given=1.0, **early)
    assert "at 1 of the 2 times" in said
    no_warnings(protective.cb_tvc, [2.0, 12.0], given=3.0, **early)


@pytest.mark.parametrize("fitter", [sp.WeibullAH, sp.ExponentialAH])
@pytest.mark.parametrize("bound", ["two-sided", "lower", "upper"])
def test_a_constant_path_warns_where_cb_does(harmful, fitter, bound):
    model = harmful[fitter]
    told = []
    for z in np.linspace(-0.24, 1.0, 7):
        row = [z]
        path = sp.StepSchedule.constant(row)
        calls = (
            _all(model.cb, 12.0, row, bound=bound),
            _all(model.cb_tvc, 12.0, path, bound=bound),
        )
        at_row, along = (
            any("can reach" in str(w.message) for w in c) for c in calls
        )
        assert at_row == along, z
        told.append(along)
    assert 0 < sum(told) < len(told)


def test_the_warning_moves_no_bound_along_a_path(protective, monkeypatch):
    from surpyval.univariate.regression.additive_hazards import _path_support

    early = dict(Z=[[0.0], [-0.5], [0.0]], xl=[0.0, 0.5, 3.0])
    x = [np.nan, -1.0, 0.0, 2.0, np.inf]
    with_it = quietly(protective.cb_tvc, x, **early)
    monkeypatch.setattr(
        _path_support, "warn_path_past_support", lambda *a, **k: None
    )
    np.testing.assert_array_equal(
        with_it, quietly(protective.cb_tvc, x, **early)
    )
    monkeypatch.undo()
    # (nothing to ask of a time before the support, or a missing one)
    no_warnings(protective.cb_tvc, [np.nan, -1.0, 0.0], **early)


# ---------------------------------------------------------------------------
# direct_adjustment
# ---------------------------------------------------------------------------

EARLY = [0.5, 1.0, 2.0]
LATE = [60.0]


@pytest.fixture(scope="module")
def adjusted():
    return sp.direct_adjustment(_fit(sp.WeibullAH, center=True), 0)


def _row_sf(adjusted, level, t):
    """The model's own ``sf`` at each row averaged (``nan`` outside its
    support), a column for each time."""
    rows = adjusted._engine.rows[adjusted.levels.index(level)]
    return quietly(adjusted.model.sf, t, rows, grid=True)


def _without(adjusted, level, t):
    S = _row_sf(adjusted, level, t)
    return int(np.isnan(S).any(axis=1).sum()), S.shape[0]


@pytest.mark.parametrize("on", ["sf", "ff", "cb"])
def test_an_adjusted_curve_over_a_negative_hazard_is_nan(adjusted, on):
    k, n = _without(adjusted, 0.0, EARLY)
    assert 0 < k < n
    said, out = _said(getattr(adjusted, on), EARLY + LATE, 0.0)
    assert f"at {k} of the {n} covariate rows" in said and "WeibullPH" in said
    assert np.isnan(out[:3]).all()
    # (a time at which every row has a survival keeps its number)
    late = no_warnings(getattr(adjusted, on), LATE, 0.0)
    assert np.isfinite(late).all()
    # (to rounding: a sum over more times at once can end a digit apart)
    np.testing.assert_allclose(out[3:], late, rtol=1e-13)


@pytest.mark.parametrize("name", ["WeibullAH", "NormalAH", "ExponentialAH"])
@pytest.mark.parametrize("center", [False, True])
def test_an_adjusted_curve_is_the_average_of_the_models_sf(name, center):
    curves = sp.direct_adjustment(_fit(getattr(sp, name), center=center), 0)
    t = np.array([0.0, 0.3, 1.0, 3.0, 6.0, 9.0, 14.0, 30.0])
    for level in curves.levels:
        np.testing.assert_allclose(
            quietly(curves.sf, t, level),
            curves._omega @ _row_sf(curves, level, t),
            rtol=1e-12,
        )


def test_a_difference_counts_the_rows_of_both_levels(adjusted):
    (a, n), (b, _) = (_without(adjusted, g, EARLY) for g in (0.0, 1.0))
    said, out = _said(adjusted.sf_diff, EARLY, 0.0, 1.0)
    assert f"at {a + b} of the {2 * n} covariate rows" in said
    for key in ("difference", "se", "lower", "upper", "p_value"):
        assert np.isnan(out[key]).all()


def test_a_difference_keeps_the_level_that_has_a_curve(adjusted):
    t = next(
        t
        for t in np.linspace(0.5, 30.0, 60)
        if _without(adjusted, 0.0, [t])[0]
        and not _without(adjusted, 1.0, [t])[0]
    )
    one = no_warnings(adjusted.sf, t, 1.0)
    for pair, key in (((0.0, 1.0), "sf_b"), ((1.0, 0.0), "sf_a")):
        _, out = _said(adjusted.sf_diff, t, *pair)
        assert np.isnan(out["difference"]) and out[key] == one


def test_a_plot_warns_once(adjusted):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    _said(adjusted.plot, EARLY + LATE, ax=ax)
    drawn = [line.get_ydata() for line in ax.get_lines()]
    for level, y in zip(adjusted.levels, drawn):
        own = quietly(adjusted.sf, EARLY + LATE, level)
        np.testing.assert_array_equal(y, own)
    plt.close(fig)


def test_an_adjusted_curve_with_no_negative_hazard_is_silent(adjusted):
    assert _without(adjusted, 0.0, LATE)[0] == 0
    no_warnings(adjusted.sf, LATE, 0.0)
    no_warnings(adjusted.cb, LATE, 0.0)
    ph = sp.direct_adjustment(_fit(sp.WeibullPH), 0)
    no_warnings(ph.sf, EARLY, 0.0)
    no_warnings(ph.sf_diff, EARLY, 0.0, 1.0)


# -- a bound that is nan is never without a word -----------------------------


@pytest.mark.parametrize("on", ONS)
def test_a_rate_far_below_a_step_of_a_coefficient_has_its_bound(
    on, monkeypatch
):
    # (of 1,000 rows with windows that end, whose likelihood rises as the
    # rate falls to 0: a difference in a coefficient of 0 went below H = 0,
    # and the bound was nan with no warning)
    x = [2.0, 3.0, 5.0, 7.0, 11.0, 13.0]
    model = quietly(sp.ExponentialAH.fit, x, [0, 1, 0, 1, 0, 1])
    params = np.array([6e-9, 0.0])
    cov = np.diag([1.4e-3, 2e-3]) ** 2
    monkeypatch.setattr(model, "_wald_state", lambda *a: (params, None, cov))
    said, out = _said(model.cb, [5.0], [1.0], on)
    assert "is negative at some times" in said
    np.testing.assert_allclose(
        out, [[0, 1 if on in ("sf", "ff") else np.inf]], atol=1e-12
    )


def test_a_quantile_that_is_infinite_says_why_it_has_no_bound(monkeypatch):
    # (as where a Gumbel's hazard is below 0 before every failure)
    model = _fit(sp.GumbelAH)
    row = np.zeros(2)
    monkeypatch.setattr(
        model, "qf", lambda p, Z: np.full(np.shape(p), -np.inf)
    )
    said, out = _said(model.quantile_cb, [0.3], row)
    assert np.isnan(out).all()
    assert "the bound is nan at 1 of the 1 points" in said
    assert "GumbelPH" in said


def test_a_covariance_that_is_missing_is_still_said_once(monkeypatch):
    model = _fit(sp.NormalAH)
    params, center, cov = model._wald_state(False, None, "wald")
    lost = (params, center, np.full_like(cov, np.nan))
    monkeypatch.setattr(model, "_wald_state", lambda *a: lost)
    assert np.isnan(no_warnings(model.cb, [X], [0.0, 0.0])).all()


@pytest.mark.parametrize("on, x", [("sf", np.nan), ("hf", np.inf)])
def test_a_time_that_is_no_number_is_not_blamed_on_the_hazard(on, x):
    model = _fit(sp.WeibullAH)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*the bound is nan")
        out = model.cb([x], [0.0, 0.0], on)
    assert np.isnan(out).all()


def test_one_point_without_a_bound_among_others_is_told_of(monkeypatch):
    model = _fit(sp.NormalAH)
    given = model._sf_bounds

    def one_lost(*args):
        out = np.array(given(*args))
        out[1] = np.nan
        return out

    monkeypatch.setattr(model, "_sf_bounds", one_lost)
    # (three times at one row of covariates)
    said, out = _said(model.cb, [X, X, np.nan], [0.0, 0.0])
    assert np.isnan(out[1:]).all() and np.isfinite(out[0]).all()
    assert "the bound is nan at 1 of the 3 points" in said
