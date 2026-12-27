"""Panel counts by cause: CauseSpecificPanelCountMCF and
CauseSpecificPanelCountRegression."""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import isotonic_regression, minimize
from scipy.stats import poisson

import surpyval as sp
from surpyval.recurrent import (
    CauseSpecificMCF,
    CauseSpecificPanelCountMCF,
    CauseSpecificPanelCountRegression,
    PanelCountMCF,
    PanelCountRegression,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

HOW = pytest.mark.parametrize("how", ["pseudo", "MLE"])
CAUSES = ("a", "b", "c")
SCALES = {"a": 2.0, "b": 3.0, "c": 4.0}
BETAS = {"a": 0.7, "b": -0.4, "c": 0.0}


def _simulate(rng, units, end, z=None, frailty_var=0.5):
    """Each unit's event times of each cause: power-law processes with
    means ``f exp(beta_k z) (t / scale_k) ** 1.5``, ``f`` one gamma frailty
    a unit (mean 1), shared by its causes."""
    out = []
    for u in range(units):
        f = rng.gamma(1 / frailty_var, frailty_var) if frailty_var else 1.0
        events = {}
        for k in CAUSES:
            rate = f * np.exp(0 if z is None else BETAS[k] * z[u])
            arrivals = np.cumsum(rng.exponential(size=300)) / rate
            t = SCALES[k] * arrivals ** (1 / 1.5)
            events[k] = t[t <= end]
        out.append(events)
    return out


def _wide(events, inspections):
    """Rows (unit, time, one count per cause since the last inspection)."""
    rows = []
    for u, (ev, ins) in enumerate(zip(events, inspections)):
        counts = [
            np.diff(np.r_[0, np.searchsorted(ev[k], ins, side="right")])
            for k in CAUSES
        ]
        rows += [(u, t, *c) for t, c in zip(ins, np.array(counts).T)]
    return pd.DataFrame(rows, columns=["i", "x", *CAUSES])


def _long(wide, causes=CAUSES):
    return wide.melt(
        [c for c in wide.columns if c not in causes],
        value_vars=list(causes),
        var_name="e",
        value_name="n",
    )


def _irregular(rng, units, end):
    return [
        np.sort(rng.uniform(0.3, end, rng.integers(1, 6)))
        for _ in range(units)
    ]


@pytest.fixture(scope="module")
def wide():
    rng = np.random.default_rng(11)
    events = _simulate(rng, 30, 8)
    out = _wide(events, _irregular(rng, 30, 8))
    out["z"] = np.arange(30)[out["i"]] % 2
    return out


def _fit(wide, how="MLE", causes=CAUSES, **kw):
    d = _long(wide, causes).sample(frac=1, random_state=3)
    return CauseSpecificPanelCountMCF.fit(
        d["x"], d["n"], i=d["i"], e=d["e"], how=how, **kw
    )


def _fit_z(wide, how="pseudo", causes=CAUSES, z=("z",), **kw):
    d = _long(wide, causes).sample(frac=1, random_state=3)
    return CauseSpecificPanelCountRegression.fit(
        d["x"], d[list(z)], d["n"], i=d["i"], e=d["e"], how=how, **kw
    )


# --- the reductions that are exact ------------------------------------------


@HOW
def test_each_cause_is_the_panel_mcf_of_its_own_counts(wide, how):
    model = _fit(wide, how)
    assert model.event_types == list(CAUSES) and model.converged
    t = [0.1, 2, 5.5, wide["x"].max(), 9, np.nan]
    for k in CAUSES:
        alone = PanelCountMCF.fit(wide["x"], wide[k], i=wide["i"], how=how)
        np.testing.assert_array_equal(model.models[k].mcf_hat, alone.mcf_hat)
        for interp in ("step", "linear"):
            np.testing.assert_array_equal(
                model.mcf(t, k, interp), alone.mcf(t, interp)
            )
        np.testing.assert_array_equal(
            model.mcf_cb(t, k, n_boot=60, random_state=1),
            alone.mcf_cb(t, n_boot=60, random_state=1),
        )
    total = sum(model.mcf(t, k) for k in CAUSES)
    np.testing.assert_allclose(model.total_mcf(t), total, rtol=1e-13)


@HOW
def test_each_cause_is_the_panel_regression_of_its_own_counts(wide, how):
    model = _fit_z(wide, how)
    assert model.converged
    t = [2, 5.5, 9]
    for k in CAUSES:
        alone = PanelCountRegression.fit(
            wide["x"], wide["z"], wide[k], i=wide["i"], how=how
        )
        np.testing.assert_array_equal(model.models[k].params, alone.params)
        np.testing.assert_array_equal(model.cif(t, [1], k), alone.mcf(t, [1]))
        np.testing.assert_array_equal(
            model.cif_cb(t, [1], k, n_boot=30, random_state=1),
            alone.mcf_cb(t, [1], n_boot=30, random_state=1),
        )
    total = sum(model.cif(t, [1], k) for k in CAUSES)
    np.testing.assert_allclose(model.total_cif(t, [1]), total, rtol=1e-13)


@HOW
def test_with_one_cause_the_total_is_the_single_cause_model(wide, how):
    t = [1, 4, 7]
    options = {"n_boot": 60, "random_state": 2, "alpha_ci": 0.1}
    model = _fit(wide, how, ("b",))
    alone = PanelCountMCF.fit(wide["x"], wide["b"], i=wide["i"], how=how)
    np.testing.assert_array_equal(model.total_mcf(t), alone.mcf(t))
    for bound in ("two-sided", "lower", "upper"):
        np.testing.assert_array_equal(
            model.total_mcf_cb(t, bound, **options),
            alone.mcf_cb(t, bound, **options),
        )
    model = _fit_z(wide, how, ("b",))
    alone = PanelCountRegression.fit(
        wide["x"], wide["z"], wide["b"], i=wide["i"], how=how
    )
    np.testing.assert_array_equal(model.total_cif(t, [1]), alone.mcf(t, [1]))
    np.testing.assert_array_equal(
        model.total_cif_cb(t, [1], **options), alone.mcf_cb(t, [1], **options)
    )


# --- the total and the fit of the pooled counts -----------------------------


@HOW
def test_the_total_is_the_pooled_fit_at_common_inspections(how):
    # Every unit inspected at the same times: both are the mean counts.
    rng = np.random.default_rng(12)
    times = np.array([1.0, 3.0, 4.0, 8.0])
    d = _wide(_simulate(rng, 25, 8), [times] * 25)
    pooled = PanelCountMCF.fit(
        d["x"], d[list(CAUSES)].sum(axis=1), i=d["i"], how=how
    )
    np.testing.assert_allclose(
        _fit(d, how).total_mcf(times), pooled.mcf(times), rtol=1e-9
    )


def test_the_totals_likelihood_is_the_pooled_fit_with_units_leaving():
    # On a common grid with units leaving, the likelihood estimate of each
    # cause is its counts over the units still observed, which add up. The
    # pseudo-likelihood's (the mean count of those inspected at each time,
    # made non-decreasing) do not where a cause needs pooling.
    rng = np.random.default_rng(13)
    grid = np.arange(1.0, 9.0)
    ends = rng.integers(3, 9, 40)
    d = _wide(_simulate(rng, 40, 8), [grid[grid <= end] for end in ends])
    n = d[list(CAUSES)].sum(axis=1)
    pooled = PanelCountMCF.fit(d["x"], n, i=d["i"])
    model = _fit(d)
    np.testing.assert_allclose(
        model.total_mcf(grid), pooled.mcf(grid), rtol=1e-8
    )
    for k in CAUSES:
        at_risk = d.groupby("x")["i"].size()
        by_hand = (d.groupby("x")[k].sum() / at_risk).cumsum()
        np.testing.assert_allclose(model.mcf(grid, k), by_hand, rtol=1e-8)


def test_the_total_is_not_the_pooled_fit_in_general():
    # Two units inspected once each, at 1 and 2. Cause a: 2 then 0, which
    # is pooled to 1, 1; cause b: 0 then 2, which is not. Added, 1 then 3;
    # the counts added, 2 then 2, are already non-decreasing.
    x, i, e = [1, 1, 2, 2], [1, 1, 2, 2], ["a", "b", "a", "b"]
    model = CauseSpecificPanelCountMCF.fit(
        x, [2, 0, 0, 2], i=i, e=e, how="pseudo"
    )
    pooled = PanelCountMCF.fit([1, 2], [2, 2], i=[1, 2], how="pseudo")
    np.testing.assert_allclose(model.total_mcf([1, 2]), [1, 3])
    np.testing.assert_allclose(pooled.mcf([1, 2]), [2, 2])


def test_the_total_and_the_pooled_fit_have_the_same_total_count(wide):
    # What always adds up: each estimate's sum over the data is the count
    # it was fitted to (over the inspections for the pseudo-likelihood,
    # over the units' last ones for the likelihood).
    n = wide[list(CAUSES)].sum(axis=1)
    last = wide.groupby("i")["x"].max()
    for how, at in (("pseudo", wide["x"]), ("MLE", last)):
        pooled = PanelCountMCF.fit(wide["x"], n, i=wide["i"], how=how)
        total = _fit(wide, how).total_mcf(at)
        np.testing.assert_allclose(
            total.sum(), pooled.mcf(at).sum(), rtol=1e-8
        )
        # ... though the two curves differ
        assert np.max(np.abs(total - pooled.mcf(at))) > 0.01


# --- against the exact event times ------------------------------------------


def _exact_rows(events, ends):
    x, i, c, e = [], [], [], []
    for u, (ev, end) in enumerate(zip(events, ends)):
        for k in CAUSES:
            t = ev[k][ev[k] <= end]
            x += list(t)
            i += [u] * t.size
            c += [0] * t.size
            e += [k] * t.size
        x, i, c, e = x + [end], i + [u], c + [1], e + [None]
    return CauseSpecificMCF.fit(x, i=i, c=c, e=e)


def test_inspection_at_every_event_gives_the_cause_specific_mcf():
    # Every unit inspected at every event time of the fleet up to its own
    # end, and at every end: the likelihood estimate is the MCF.
    rng = np.random.default_rng(14)
    events = _simulate(rng, 20, 6)
    ends = rng.uniform(3, 6, 20)
    grid = np.unique(
        np.concatenate(
            [ev[k][ev[k] <= end] for ev, end in zip(events, ends) for k in ev]
            + [ends]
        )
    )
    d = _wide(events, [grid[grid <= end] for end in ends])
    model, exact = _fit(d), _exact_rows(events, ends)
    for k in CAUSES:
        np.testing.assert_allclose(
            model.mcf(grid, k), exact.mcf(grid, k), rtol=1e-7, atol=1e-9
        )


@HOW
def test_fine_own_inspections_approach_the_cause_specific_mcf(how):
    # Each unit inspected at its own times, about every 0.05 (tolerance
    # fixed before the run, as for one cause: 5% of the MCF at the end).
    rng = np.random.default_rng(15)
    events = _simulate(rng, 100, 8)
    inspections = [
        np.unique(np.r_[np.cumsum(rng.uniform(0.02, 0.08, 400)), 8.0])
        for _ in events
    ]
    inspections = [t[t <= 8.0] for t in inspections]
    model = _fit(_wide(events, inspections), how)
    exact = _exact_rows(events, [8.0] * 100)
    t = np.array([1.0, 3.0, 5.0, 7.9])
    for k in CAUSES:
        gap = np.max(np.abs(model.mcf(t, k) - exact.mcf(t, k)))
        assert gap < 0.05 * exact.mcf(8.0, k)


# --- against a likelihood written here --------------------------------------


def test_the_causes_maximise_the_joint_pseudo_likelihood():
    # The pseudo-likelihood of every cause's cumulative counts, written
    # with scipy's Poisson, over both causes' baselines and coefficients
    # at once: a general search finds no higher point than the fit's.
    rng = np.random.default_rng(16)
    z = np.arange(10) % 2
    d = _wide(_simulate(rng, 10, 6, z), [np.array([2.0, 4, 6])] * 10)
    d["z"] = z[d["i"]]
    causes = ("a", "b")
    model = _fit_z(d, causes=causes)
    N = np.stack([d.groupby("i")[k].cumsum() for k in causes])
    at = np.searchsorted([2.0, 4, 6], d["x"])

    def negll(u):
        u = u.reshape(2, 4)
        lam = np.cumsum(np.exp(u[:, 1:]), axis=1)
        mean = lam[:, at] * np.exp(u[:, :1] * d["z"].to_numpy())
        return -poisson.logpmf(N, mean).sum()

    fit = np.stack(
        [
            np.r_[
                model.models[k].params,
                np.log(np.diff(np.r_[0, model.models[k].baseline_hat])),
            ]
            for k in causes
        ]
    )
    res = minimize(negll, np.zeros(8), method="BFGS", options={"gtol": 1e-8})
    assert abs(-res.fun + negll(fit.ravel())) < 1e-8
    np.testing.assert_allclose(res.x.reshape(2, 4), fit, atol=1e-4)


# --- the bounds on the total ------------------------------------------------


def test_the_total_bounds_against_a_unit_bootstrap_written_here(wide):
    # 4000 resamples each; the Monte Carlo error of a 2.5% end is about
    # 0.04 standard deviations, 1% of the width; tolerance 10% of it.
    d = wide.sort_values(["i", "x"])
    groups = [
        {"x": g["x"].to_numpy(), **{k: np.cumsum(g[k]) for k in CAUSES}}
        for _, g in d.groupby("i")
    ]
    grid = np.unique(d["x"])
    t = np.array([3.0, 6.0])
    rng = np.random.default_rng(17)
    draws = []
    for _ in range(4000):
        pick = [groups[j] for j in rng.integers(len(groups), size=30)]
        x = np.concatenate([g["x"] for g in pick])
        total = np.zeros(2)
        for k in CAUSES:
            N = np.concatenate([g[k] for g in pick])
            at = np.searchsorted(grid, x)
            w = np.bincount(at, minlength=grid.size)
            on = w > 0
            mean = np.bincount(at, N, grid.size)[on] / w[on]
            fit = isotonic_regression(mean, weights=w[on]).x
            total += fit[np.searchsorted(grid[on], t, side="right") - 1]
        draws.append(total)
    by_hand = np.quantile(draws, [0.025, 0.975], axis=0).T
    cb = _fit(wide, "pseudo").total_mcf_cb(t, n_boot=4000, random_state=1)
    width = (by_hand[:, 1] - by_hand[:, 0])[:, None]
    assert np.all(np.abs(cb - by_hand) < 0.1 * width)


def test_the_total_bounds_keep_the_dependence_between_the_causes():
    # The same counts for both causes: the total is twice either in every
    # resample. Counts that add up to 4 in every unit: the total is 4 in
    # every resample. Neither holds of bounds that take the causes apart.
    rng = np.random.default_rng(18)
    a = rng.integers(0, 5, 20)
    x, i = [5.0] * 20, np.arange(20)

    def fit(b):
        return CauseSpecificPanelCountMCF.fit(
            x + x, np.r_[a, b], i=np.r_[i, i], e=["a"] * 20 + ["b"] * 20
        )

    options = {"n_boot": 400, "random_state": 1}
    model = fit(a)
    np.testing.assert_allclose(
        model.total_mcf_cb(5, **options), 2 * model.mcf_cb(5, "a", **options)
    )
    model = fit(4 - a)
    low, high = model.mcf_cb(5, "a", **options)
    assert high - low > 0.5
    np.testing.assert_allclose(model.total_mcf_cb(5, **options), [4, 4])


def test_a_contrast_from_the_joint_refits():
    # The same counts: no difference in any resample.
    d = pd.DataFrame(
        {
            "i": np.repeat(np.arange(12), 2),
            "x": np.tile([3.0, 7.0], 12),
            "z": np.repeat(np.arange(12) % 2, 2),
        }
    )
    d["a"] = np.random.default_rng(19).poisson(1.5, 24)
    d["b"] = d["a"]
    draws = _fit(d, causes=("a", "b")).bootstrap(50, 1)
    assert draws.shape == (50, 2, 2)
    np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
    betas, bases = _fit_z(d, causes=("a", "b")).bootstrap(50, 1)
    assert betas.shape == (50, 2, 1) and bases.shape == (50, 2, 2)
    np.testing.assert_array_equal(betas[:, 0], betas[:, 1])


def test_a_resample_without_a_cause_counts_it_as_zero():
    # Cause b has one event, on one unit: a third of the resamples have
    # none, and its mean is 0 in those, for the total as for the MCF.
    x = np.repeat([[4.0, 8.0]], 8, axis=0).ravel()
    i = np.repeat(np.arange(8), 2)
    z = i % 2
    a = np.array([1, 2, 0, 1, 2, 2, 1, 1, 0, 1, 1, 3, 1, 0, 2, 1])
    b = np.zeros(16)
    b[[1, 7]] = 1
    model = CauseSpecificPanelCountRegression.fit(
        np.r_[x, x],
        np.r_[z, z],
        np.r_[a, b],
        i=np.r_[i, i],
        e=["a"] * 16 + ["b"] * 16,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        betas, bases = model.bootstrap(300, random_state=1)
    none = np.isnan(betas[:, 1, 0]) & ~np.isnan(betas[:, 0, 0])
    assert none.any()
    assert np.all(bases[none, 1] == 0) and np.all(bases[none, 0, -1] > 0)


@pytest.mark.parametrize("method", ["wald", "lr", "exact"])
def test_other_bounds_are_refused_by_name(wide, method):
    model, reg = _fit(wide, "pseudo"), _fit_z(wide)
    for name, call in {
        "mcf_cb": lambda **k: model.mcf_cb([2], "a", **k),
        "total_mcf_cb": lambda **k: model.total_mcf_cb([2], **k),
        "cif_cb": lambda **k: reg.cif_cb([2], [1], "a", **k),
        "total_cif_cb": lambda **k: reg.total_cif_cb([2], [1], **k),
    }.items():
        with pytest.raises(ValueError, match=name) as info:
            call(method=method)
        assert "bootstrap" in str(info.value)


def test_coefficients_are_the_single_models_estimates_and_bounds(wide):
    model = _fit_z(wide)
    table = model.coefficients(0.1, n_boot=60, random_state=4)
    assert list(table.index) == [(k, "z") for k in CAUSES] or list(
        table.index
    ) == [(k, "coef_0") for k in CAUSES]
    for k in CAUSES:
        alone = model.models[k]
        row = table.loc[k].iloc[0]
        assert row["coef"] == alone.params[0]
        assert row["se(coef)"] == alone.standard_errors(60, 4)[0]
        cb = alone.param_cb(
            alone.parameter_names[0], 0.1, n_boot=60, random_state=4
        )
        assert [row["coef lower 90%"], row["coef upper 90%"]] == list(cb)


# --- recovery ---------------------------------------------------------------


@HOW
def test_recovery_with_a_frailty_shared_by_the_causes(how):
    # 400 units, a gamma frailty of variance 0.5 shared by the causes;
    # tolerances fixed in advance: 0.15 on each coefficient (as for one
    # cause), 15% on the total at 6.
    rng = np.random.default_rng(20)
    z = rng.integers(0, 2, 400)
    d = _wide(_simulate(rng, 400, 8, z), _irregular(rng, 400, 8))
    d["z"] = z[d["i"]]
    model = _fit_z(d, how)
    assert model.converged
    for k in CAUSES:
        assert abs(model.models[k].params[0] - BETAS[k]) < 0.15
    for at in (0, 1):
        truth = sum(
            np.exp(BETAS[k] * at) * (6 / SCALES[k]) ** 1.5 for k in CAUSES
        )
        assert abs(model.total_cif(6, [at]) / truth - 1) < 0.15


# --- the data form ----------------------------------------------------------

X = [2, 2, 5, 9, 9, 3, 3, 8, 8]
N = [1, 0, 0, 1, 1, 1, 0, 2, 0]
U = [1, 1, 1, 1, 1, 2, 2, 2, 2]
E = ["a", "b", None, "a", "b", "a", "b", "a", "b"]


def test_an_inspection_that_found_nothing_is_a_zero_for_every_cause():
    short = CauseSpecificPanelCountMCF.fit(X, N, i=U, e=E)
    full = CauseSpecificPanelCountMCF.fit(
        X + [5],
        N + [0],
        i=U + [1],
        e=["a" if v is None else v for v in E] + ["b"],
    )
    for k in ("a", "b"):
        np.testing.assert_array_equal(
            short.models[k].mcf_hat, full.models[k].mcf_hat
        )


def test_an_unlisted_count_is_refused_or_read_as_zero():
    keep = [k for k in range(9) if k not in (1, 6)]
    rows = [[v[k] for k in keep] for v in (X, N, U, E)]
    with pytest.raises(ValueError, match="2 of the 10 counts") as info:
        CauseSpecificPanelCountMCF.fit(rows[0], rows[1], i=rows[2], e=rows[3])
    message = str(info.value)
    assert "unit 1 at x = 2.0 has none for cause 'b'" in message
    assert "unlisted='zero'" in message and "not looked for" in message
    zero = CauseSpecificPanelCountMCF.fit(
        rows[0], rows[1], i=rows[2], e=rows[3], unlisted="zero"
    )
    full = CauseSpecificPanelCountMCF.fit(X, N, i=U, e=E)
    np.testing.assert_array_equal(zero.total_mcf(X), full.total_mcf(X))


@pytest.mark.parametrize(
    "change, match",
    [
        ({"e": [None] + E[1:]}, r"1 event\(s\) on 1 row\(s\) have no cause"),
        ({"e": None}, "e is required"),
        ({"e": E[:-1]}, "e must have one cause per row"),
        ({"e": "aaaaaaaaa"}, "e must have one cause per row"),
        ({"e": [["a"]] * 9}, "e must hold causes"),
        ({"e": [None] * 9, "n": [0] * 9}, "No row of e names a cause"),
        ({"e": ["b"] + E[1:]}, "two rows for cause 'b'"),
        ({"x": [5] + X[1:]}, "a row with no cause beside"),
        ({"x": [0] + X[1:]}, "must be positive"),
        ({"n": [0.5] + N[1:]}, "integer"),
        ({"n": [-1] + N[1:]}, "not negative"),
        ({"i": U[:-1]}, "one unit id per row"),
        ({"unlisted": "skip"}, "unlisted"),
        ({"how": "poisson"}, "how"),
    ],
)
def test_refused_data(change, match):
    data = {"x": X, "n": N, "i": U, "e": E, **change}
    with pytest.raises(ValueError, match=match):
        CauseSpecificPanelCountMCF.fit(**data)
    with pytest.raises(ValueError, match=match):
        CauseSpecificPanelCountRegression.fit(Z=[0] * 5 + [1] * 4, **data)


def test_covariates_are_one_row_a_unit_over_the_causes():
    with pytest.raises(ValueError, match="Unit 1 has covariates that change"):
        CauseSpecificPanelCountRegression.fit(
            X, [0, 1, 0, 0, 0, 1, 1, 1, 1], N, i=U, e=E
        )


def test_unknown_cause_and_wrong_covariates_are_refused(wide):
    model, reg = _fit(wide, "pseudo"), _fit_z(wide)
    for call in (
        lambda: model.mcf(2, "d"),
        lambda: model.mcf_cb(2, "d"),
        lambda: reg.cif(2, [1], "d"),
        lambda: reg.cif_cb(2, [1], "d"),
    ):
        with pytest.raises(ValueError, match="Unknown cause 'd'"):
            call()
    with pytest.raises(ValueError, match="one value per covariate"):
        reg.total_cif_cb(2, [1, 2])


def test_a_cause_never_found():
    e = ["a", "b"] * 4
    x, i = [3, 3, 7, 7] * 2, [1] * 4 + [2] * 4
    n = [1, 0, 2, 0, 0, 0, 1, 0]
    model = CauseSpecificPanelCountMCF.fit(x, n, i=i, e=e)
    np.testing.assert_array_equal(model.mcf([3, 7], "b"), [0, 0])
    np.testing.assert_array_equal(
        model.total_mcf([3, 7]), model.mcf([3, 7], "a")
    )
    with pytest.warns(UserWarning, match="No event of cause 'b'"):
        cb = model.mcf_cb(7, "b", n_boot=50, random_state=1)
    np.testing.assert_array_equal(cb, [0, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.total_mcf_cb(7, n_boot=50, random_state=1, alpha_ci=0.2)
    with pytest.raises(ValueError, match=r"No events of cause\(s\) 'b'"):
        CauseSpecificPanelCountRegression.fit(
            x, [0] * 4 + [1] * 4, n, i=i, e=e
        )


def test_a_cause_not_found_in_a_group_is_refused(wide):
    """The pseudo-likelihood of that cause, written here with a mean of
    ``t`` in the group that counted it: it rises as the other group's
    expected counts fall."""
    d = wide.copy()
    d.loc[d["z"] == 0, "b"] = 0
    for how in ("pseudo", "MLE"):
        with pytest.raises(NoFiniteMaximumError, match="cause 'b' runs off"):
            _fit_z(d, how)
    # The coefficients of a and c alone are finite
    assert _fit_z(d.drop(columns="b"), causes=("a", "c")).converged
    total = d.groupby("i")["b"].cumsum()

    def value(beta):
        mean = d["x"] * np.exp(beta * (d["z"] - 1))
        return float(np.sum(total * np.log(mean) - mean))

    assert np.all(np.diff([value(b) for b in (0, 2, 5, 10)]) > 0)


def test_warnings_name_the_cause_and_come_once(wide):
    d = wide.copy()
    d.loc[d["z"] == 0, "b"] = 0
    with fit_anyway(), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _fit_z(d)
    assert len(caught) == 1
    assert "pseudo-likelihood of cause 'b' keeps" in str(caught[0].message)
    assert not model.converged and model.models["a"].converged
    d = wide.assign(z2=2 * wide["z"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _fit_z(d, z=("z", "z2"))
    assert len(caught) == 1
    assert list(model.aliased) == [1]
    without = _fit_z(d)
    np.testing.assert_allclose(
        model.total_cif_cb([4], [1, 5], n_boot=30, random_state=1),
        without.total_cif_cb([4], [1], n_boot=30, random_state=1),
        rtol=1e-12,
    )
    again = CauseSpecificPanelCountRegression.from_dict(model.to_dict())
    assert np.isnan(again.models["a"].params[1])


# --- entry points, saving, plotting -----------------------------------------


def test_fit_from_df_names_the_coefficients(wide):
    d = _long(wide)
    a = CauseSpecificPanelCountMCF.fit_from_df(
        d, "x", "n", i_col="i", e_col="e", unit="h"
    )
    np.testing.assert_array_equal(a.total_mcf(5), _fit(wide).total_mcf(5))
    assert a.unit == "h"
    b = CauseSpecificPanelCountRegression.fit_from_df(
        d, "x", ["z"], "n", i_col="i", e_col="e"
    )
    assert b.feature_names == ["z"]
    assert b.models["c"].parameter_names == ["z"]
    np.testing.assert_array_equal(
        b.total_cif(5, [1]), _fit_z(wide).total_cif(5, [1])
    )


@HOW
def test_saving_and_loading(wide, how):
    d = _long(wide)
    labels = {"a": ("x", 1), "b": 2, "c": "c"}
    e = np.empty(len(d), dtype=object)
    e[:] = [labels[k] for k in d["e"]]
    t, options = [2, 6], {"n_boot": 20, "random_state": 1, "alpha_ci": 0.2}
    m = CauseSpecificPanelCountMCF.fit(d["x"], d["n"], i=d["i"], e=e, how=how)
    r = CauseSpecificPanelCountRegression.fit(
        d["x"], d["z"], d["n"], i=d["i"], e=e, how=how
    )
    for model in (m, r):
        text = json.dumps(model.to_dict(), allow_nan=False)
        for again in (
            sp.from_dict(json.loads(text)),
            pickle.loads(pickle.dumps(model)),
        ):
            assert type(again) is type(model)
            assert again.event_types == model.event_types
            assert repr(again) == repr(model)
            if model is m:
                np.testing.assert_array_equal(
                    again.total_mcf_cb(t, **options),
                    model.total_mcf_cb(t, **options),
                )
                np.testing.assert_array_equal(
                    again.mcf(t, ("x", 1)), model.mcf(t, ("x", 1))
                )
            else:
                np.testing.assert_allclose(
                    again.total_cif_cb(t, [1], **options),
                    model.total_cif_cb(t, [1], **options),
                    rtol=1e-5,
                )


def test_plot(wide):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = _fit(wide, "pseudo")
    fig, ax = plt.subplots()
    out = model.plot(ax=ax, n_boot=60, random_state=1)
    assert out is ax
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == list(CAUSES)
    line = ax.get_lines()[0]
    np.testing.assert_array_equal(line.get_xdata(), np.r_[0, model.x])
    np.testing.assert_array_equal(
        line.get_ydata(), np.r_[0, model.models["a"].mcf_hat]
    )
    plt.close(fig)


def test_a_surpyval_data_is_refused_in_words():
    data = sp.SurpyvalData(x=[2, 5, 9], c=[0, 0, 1], i=[1, 1, 1])
    with pytest.raises(TypeError, match="CauseSpecificMCF.fit"):
        CauseSpecificPanelCountMCF.fit(data, [1, 0, 2])
