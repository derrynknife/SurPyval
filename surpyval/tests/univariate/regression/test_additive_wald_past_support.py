"""Bounds and averages of an additive hazards model that take in a negative
failure rate, where the model is not a distribution, say so: the Wald
``cb``, ``quantile_cb`` and ``rmst_cb`` (#1987) and the curves of
``direct_adjustment`` (#2007). They warn; no number moves."""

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


@pytest.mark.parametrize("name", CALLS)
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


@pytest.mark.parametrize("name", ["cb-sf", "cb-hf", "quantile_cb", "rmst_cb"])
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
        type(centred), "_warn_wald_past_support", lambda *a: None
    )
    np.testing.assert_array_equal(quietly(CALLS[name], centred, Z), with_it)


# ---------------------------------------------------------------------------
# direct_adjustment
# ---------------------------------------------------------------------------

EARLY = [0.5, 1.0, 2.0]


@pytest.fixture(scope="module")
def adjusted():
    return sp.direct_adjustment(_fit(sp.WeibullAH, center=True), 0)


def _above_1(adjusted, level, t):
    """How many rows have a predicted survival above 1 at a time ``t``."""
    S = adjusted._engine.row_sf(np.asarray(t, float))
    g = adjusted.levels.index(level)
    return int((S[g] > 1 + 1e-9).any(axis=1).sum()), S.shape[1]


@pytest.mark.parametrize("on", ["sf", "ff", "cb"])
def test_an_adjusted_curve_over_a_negative_hazard_warns(adjusted, on):
    k, n = _above_1(adjusted, 0.0, EARLY)
    assert 0 < k < n
    said, out = _said(getattr(adjusted, on), EARLY, 0.0)
    assert f"at {k} of the {n} rows averaged" in said
    assert "above 1" in said and "WeibullPH" in said
    if on == "sf":  # (the number is left as it was)
        assert np.all(out > 1)
        S = adjusted._engine.row_sf(np.array(EARLY))[0]
        np.testing.assert_allclose(out, adjusted._omega @ S, rtol=1e-14)


def test_a_difference_counts_the_rows_of_both_levels(adjusted):
    (a, n), (b, _) = (_above_1(adjusted, g, EARLY) for g in (0.0, 1.0))
    said, _ = _said(adjusted.sf_diff, EARLY, 0.0, 1.0)
    assert f"at {a + b} of the {2 * n} rows averaged" in said


def test_a_plot_warns_once(adjusted):
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    _said(adjusted.plot, EARLY, ax=ax)
    drawn = [line.get_ydata() for line in ax.get_lines()]
    for level, y in zip(adjusted.levels, drawn):
        np.testing.assert_array_equal(y, quietly(adjusted.sf, EARLY, level))
    plt.close(fig)


def test_an_adjusted_curve_with_no_negative_hazard_is_silent(adjusted):
    late = [60.0]
    assert _above_1(adjusted, 0.0, late)[0] == 0
    no_warnings(adjusted.sf, late, 0.0)
    no_warnings(adjusted.cb, late, 0.0)
    # (at 0 every cumulative hazard is 0)
    no_warnings(adjusted.sf, 0.0, 0.0)
    ph = sp.direct_adjustment(_fit(sp.WeibullPH), 0)
    no_warnings(ph.sf, EARLY, 0.0)
    no_warnings(ph.sf_diff, EARLY, 0.0, 1.0)
