"""Dabrowska's bivariate survival estimator.

References:

- with no censoring, the empirical joint survival function, exactly;
- its margins are the Kaplan-Meier estimates, exactly;
- R's ``mhazard::npSurv2(estimator = "dabrowska")`` on three data sets
  (``scripts/reference/reference_r_mhazard_dabrowska.R``);
- a small hand-worked example;
- the influence function against finite differences of the weighted
  estimate, and its standard error against the bootstrap's;
- recovery of a Clayton copula's joint survival in simulation.
"""

import json
from pathlib import Path

import numpy as np
import pytest

import surpyval as sp
from surpyval import multivariate as mv
from surpyval.multivariate import Dabrowska, MultivariateSurpyvalData
from surpyval.multivariate.nonparametric.dabrowska import _evaluate

REFERENCE = (
    Path(__file__).parents[1]
    / "reference"
    / "data"
    / "mhazard_dabrowska_r.json"
)


def _data(seed=3, N=60):
    rng = np.random.default_rng(seed)
    x = np.ceil(rng.weibull(1.3, (N, 2)) * 6)
    c = (rng.random((N, 2)) < 0.3).astype(int)
    n = rng.integers(1, 3, N)
    return x, c, n


Q = np.array([[1.5, 2.5], [3, 3], [5, 1], [0.5, 4], [7, 7], [2, 0.2], [4, 6]])


@pytest.mark.parametrize("seed", range(4))
def test_uncensored_is_the_empirical_joint_survival(seed):
    rng = np.random.default_rng(seed)
    x = rng.integers(1, 8, (30, 2)).astype(float)  # many ties
    model = Dabrowska.fit(x)
    q = rng.uniform(0, 9, (200, 2))
    empirical = np.array(
        [np.mean((x[:, 0] > a) & (x[:, 1] > b)) for a, b in q]
    )
    np.testing.assert_allclose(model.sf(q), empirical, atol=1e-14)
    ff = np.array([np.mean((x[:, 0] <= a) & (x[:, 1] <= b)) for a, b in q])
    np.testing.assert_allclose(model.ff(q), ff, atol=1e-14)


def test_margins_are_kaplan_meier():
    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    s = np.linspace(0, 20, 81)
    zero = np.zeros_like(s)
    for d, pts in enumerate(
        [np.column_stack([s, zero]), np.column_stack([zero, s])]
    ):
        km = sp.KaplanMeier.fit(x[:, d], c=c[:, d], n=n).sf(s)
        np.testing.assert_allclose(model.sf(pts), km, atol=1e-14)
        np.testing.assert_allclose(model.margins[d].sf(s), km, atol=1e-14)


@pytest.mark.parametrize("name", ["continuous", "ties", "small"])
def test_against_r_mhazard(name):
    ref = json.loads(REFERENCE.read_text())[name]
    x = np.column_stack([ref["x1"], ref["x2"]])
    c = 1 - np.column_stack([ref["d1"], ref["d2"]])
    model = Dabrowska.fit(x, c=c)
    np.testing.assert_allclose(model.t1, ref["t1"], rtol=0, atol=0)
    np.testing.assert_allclose(model.t2, ref["t2"], rtol=0, atol=0)
    got = model.sf_grid(model.t1, model.t2)
    np.testing.assert_allclose(got, np.array(ref["sf"]), atol=1e-13)


def test_hand_worked():
    # Four pairs; the second's second lifetime is censored at 1.
    #   (1, 2), (2, 1+), (3, 4), (4, 3)
    # U = {1, 2, 3, 4}, V = {2, 3, 4}. S1(1.5) = 3/4; S2(2.5): at 2, 3 at
    # risk, 1 fails: 2/3. At (u, v) = (1, 2): Y = 3 at risk in both
    # (rows 1, 3, 4), a = 1 (row 1 fails at 1), b = 1 (row 1 fails at 2),
    # c = 1, m = 2: the factor 3 * 2 / (2 * 2) = 3/2. So S(1.5, 2.5) =
    # 3/4 * 2/3 * 3/2 = 3/4; the empirical answer would be 3/4 too (only
    # row 1 has failed in both by then).
    x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
    c = np.array([[0, 0], [0, 1], [0, 0], [0, 0]])
    model = Dabrowska.fit(x, c=c)
    assert model.sf([[1.5, 2.5]])[0] == pytest.approx(0.75, abs=1e-15)
    assert model.sf([[1.5, 0.0]])[0] == pytest.approx(0.75, abs=1e-15)
    assert model.sf([[0.0, 2.5]])[0] == pytest.approx(2 / 3, abs=1e-15)
    # At (2.5, 3.5): S1 = 1/2, S2 = 2/3 * 1/2 = 1/3; the factors at
    # (1, 2) 3/2, at (2, *) 1 (Y = 2 at (2, 2): rows 3, 4; a = 0), at
    # (1, 3): Y = 2 (rows 3, 4), a = 0 -> 1. So 1/2 * 1/3 * 3/2 = 1/4.
    assert model.sf([[2.5, 3.5]])[0] == pytest.approx(0.25, abs=1e-15)


def test_influence_is_the_derivative():
    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    h = 1e-6
    for on in ("sf", "ff"):
        analytic = model.influence(Q, on)
        numeric = np.empty_like(analytic)
        for i in range(len(x)):
            w = n.astype(float)
            w[i] += h
            up = _evaluate(model._grid, model._grid.counts(w), Q)
            w[i] -= 2 * h
            down = _evaluate(model._grid, model._grid.counts(w), Q)

            def value(e):
                S, S1, S2 = e
                return S if on == "sf" else 1 - S1 - S2 + S

            numeric[i] = (value(up) - value(down)) / (2 * h)
        np.testing.assert_allclose(analytic, numeric, atol=1e-8)


def test_standard_error_agrees_with_the_bootstrap():
    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    se = model.standard_errors(Q)
    rng = np.random.default_rng(2)
    total = int(n.sum())
    draws = np.array(
        [
            _evaluate(
                model._grid,
                model._grid.counts(
                    rng.multinomial(total, n / total).astype(float)
                ),
                Q,
            )[0]
            for _ in range(2000)
        ]
    )
    np.testing.assert_allclose(se, draws.std(axis=0), rtol=0.1)


def test_cb():
    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    sf = model.sf(Q)
    for method in ("wald", "bootstrap"):
        kw = dict(method=method, n_boot=200, random_state=1)
        cb = model.cb(Q, **kw)
        assert cb.shape == (len(Q), 2)
        assert np.all(cb[:, 0] <= sf) and np.all(sf <= cb[:, 1])
        assert np.all((cb >= 0) & (cb <= 1))
        lower = model.cb(Q, bound="lower", **kw)
        assert lower.shape == (len(Q),)
    one = model.cb([3.0, 3.0])
    assert one.shape == (2,)
    # One point's joint distribution function is negative (-0.002, the
    # estimator's small-sample property): its logit bound does not exist,
    # so it is nan, with a warning; it was the bare estimate, silently
    point = model.ff(Q)
    assert (point < 0).sum() == 1
    with pytest.warns(UserWarning, match="1 of 7 points.*bootstrap"):
        ff = model.cb(Q, on="ff")
    assert np.isnan(ff[point < 0]).all()
    ok = point >= 0
    assert np.all(ff[ok, 0] <= point[ok]) and np.all(point[ok] <= ff[ok, 1])
    with pytest.raises(ValueError, match="likelihood"):
        model.cb(Q, method="lr")


def test_recovers_a_clayton_copula():
    # 1,000 pairs from a Clayton copula (Kendall's tau 0.5) with Weibull
    # margins, each series censored by its own exponential time (about
    # 25% and 30% censored). Seed and tolerances fixed before the run.
    margins = [
        sp.Weibull.from_params([10, 2]),
        sp.Weibull.from_params([5, 1.5]),
    ]
    truth = mv.Clayton.from_params([2.0], margins)
    T = truth.random(1000, random_state=11)
    rng = np.random.default_rng(12)
    C = rng.exponential([30.0, 14.0], (1000, 2))
    x = np.minimum(T, C)
    c = (T > C).astype(int)
    model = Dabrowska.fit(x, c=c)
    pts = np.array([[a, b] for a in (4.0, 8.0, 12.0) for b in (2.0, 4.0, 7.0)])
    err = model.sf(pts) - truth.sf(pts)
    se = model.standard_errors(pts)
    assert np.max(np.abs(err)) < 0.04
    assert np.all(np.abs(err) < 3.5 * se)
    # Dependence is seen: the estimate is far from the product of margins
    km = [m.sf(pts[:, d]) for d, m in enumerate(model.margins)]
    assert np.all(model.sf(pts) > km[0] * km[1])


def test_fit_from_multivariate_data_and_counts():
    x, c, n = _data()
    data = MultivariateSurpyvalData(x, c=c, n=n, names=("eye 1", "eye 2"))
    a = Dabrowska.fit(data)
    b = Dabrowska.fit(np.repeat(x, n, axis=0), c=np.repeat(c, n, axis=0))
    np.testing.assert_allclose(a.sf(Q), b.sf(Q), atol=1e-14)
    assert a.names == ("eye 1", "eye 2")
    with pytest.raises(ValueError, match="not both"):
        Dabrowska.fit(data, c=c)


def test_grid_and_points_agree():
    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    a, b = np.array([0.5, 2.0, 4.0]), np.array([1.0, 3.0])
    grid = model.sf_grid(a, b)
    assert grid.shape == (3, 2)
    for i, s in enumerate(a):
        for j, t in enumerate(b):
            assert grid[i, j] == model.sf([[s, t]])[0]


def test_serialisation_round_trip():
    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    again = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    np.testing.assert_array_equal(again.sf(Q), model.sf(Q))


def test_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x, c, n = _data()
    ax = Dabrowska.fit(x, c=c, n=n).plot()
    assert ax.get_title() == "Joint survival (Dabrowska)"
    Dabrowska.fit(x, c=c, n=n).plot(filled=False)
    plt.close("all")


def test_repr():
    x, c, n = _data()
    text = repr(Dabrowska.fit(x, c=c, n=n))
    assert text.startswith("Non-parametric joint survival of two lifetimes")
    assert "Dabrowska" in text


@pytest.mark.parametrize(
    "kwargs, match",
    [
        (
            dict(x=np.array([[1.0, 2.0], [2.0, 3.0]]), c=[[0, -1], [0, 0]]),
            "left-censored",
        ),
        (
            dict(
                x=np.array([[1.0, 2.0], [2.0, 3.0]]),
                c=np.array([[0, 2], [0, 0]]),
                xl=np.array([[1.0, 1.0], [2.0, 3.0]]),
                xr=np.array([[1.0, 2.0], [2.0, 3.0]]),
            ),
            "interval-censored",
        ),
        (
            dict(
                x=np.array([[1.0, 2.0], [2.0, 3.0]]),
                t=np.array([[[0.5, np.inf], [-np.inf, np.inf]]] * 2),
            ),
            "truncated",
        ),
        (dict(x=np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0]])), "3 series"),
    ],
)
def test_refusals_name_the_alternative(kwargs, match):
    with pytest.raises(ValueError, match=match):
        Dabrowska.fit(MultivariateSurpyvalData(**kwargs))
    if set(kwargs) <= {"x", "c"}:
        with pytest.raises(ValueError, match=match):
            Dabrowska.fit(**kwargs)


def test_missing_query_is_nan():
    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    out = model.sf([[np.nan, 1.0], [1.0, 1.0]])
    assert np.isnan(out[0]) and np.isfinite(out[1])


def test_fit_from_df():
    import pandas as pd

    x, c, n = _data()
    df = pd.DataFrame(
        {"a": x[:, 0], "b": x[:, 1], "ca": c[:, 0], "cb": c[:, 1], "n": n}
    )
    got = Dabrowska.fit_from_df(df, ["a", "b"], ["ca", "cb"], "n")
    np.testing.assert_array_equal(got.sf(Q), Dabrowska.fit(x, c=c, n=n).sf(Q))


@pytest.mark.parametrize(
    "corner", [(1.5, 2.5), (0.5, 0.5), (0.01, 3.0), (np.inf, np.inf)]
)
def test_the_grid_cut_to_a_corner_is_the_estimate_there(corner):
    """A bootstrap resample builds only the corner of the grid its points
    are in: the estimate there is the full grid's, bit for bit."""
    from surpyval.multivariate.nonparametric.dabrowska import _evaluate

    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    grid = model._grid
    cut = grid.upto(*corner)
    rng = np.random.default_rng(721)
    pts = np.column_stack(
        [
            np.linspace(0, min(corner[0], 10.0), 7),
            np.linspace(0, min(corner[1], 10.0), 7),
        ]
    )
    for _ in range(10):
        w = rng.multinomial(int(n.sum()), n / n.sum()).astype(float)
        full = _evaluate(grid, grid.counts(w), pts)
        part = _evaluate(cut, cut.counts(w), pts)
        for a, b in zip(full, part):
            np.testing.assert_array_equal(a, b)


def test_the_bootstrap_bound_is_the_full_grid_percentile():
    from surpyval.multivariate.nonparametric.dabrowska import _evaluate

    x, c, n = _data()
    model = Dabrowska.fit(x, c=c, n=n)
    pts = np.array([[1.0, 1.5], [2.0, 0.5]])
    got = model.cb(pts, method="bootstrap", n_boot=50, random_state=7)
    rng = np.random.default_rng(7)
    total = int(n.sum())
    draws = []
    for _ in range(50):
        w = rng.multinomial(total, n / total).astype(float)
        draws.append(_evaluate(model._grid, model._grid.counts(w), pts)[0])
    # the (n + 1) p rule (Davison & Hinkley 1997, section 5.2.2)
    want = np.quantile(
        np.array(draws), [0.025, 0.975], axis=0, method="weibull"
    ).T
    np.testing.assert_array_equal(got, want)


def test_a_series_with_no_failures_leaves_the_other_margin():
    """With every unit of the first series censored, its margin is 1 and
    the joint survival is the second series' Kaplan-Meier estimate (this
    raised an IndexError)."""
    x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
    c = np.array([[1, 0], [1, 0], [1, 0], [1, 1]])
    model = Dabrowska.fit(x, c=c)
    pts = np.array([[2.0, 0.5], [2.0, 2.0], [5.0, 3.5]])
    np.testing.assert_allclose(model.sf(pts), [1.0, 0.5, 0.5])
    np.testing.assert_allclose(model.sf(pts), model.margins[1].sf(pts[:, 1]))
    assert model.cb(
        pts, method="bootstrap", n_boot=20, random_state=1
    ).shape == (
        3,
        2,
    )


def test_issue_1602_an_infinite_exact_time_is_refused_naming_x():
    # It was fitted, as an event at infinity.
    from surpyval.multivariate import Dabrowska

    x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [np.inf, 3.0]])
    with pytest.raises(ValueError, match="Series 0.*finite in 'x'"):
        Dabrowska.fit(x)
    # censored there, it is a lifetime that never ended while watched
    c = np.array([[0, 0], [0, 0], [0, 0], [1, 0]])
    assert Dabrowska.fit(np.where(np.isinf(x), 5.0, x), c=c) is not None


def test_issue_1602_points_of_the_wrong_width_name_x():
    from surpyval.multivariate import Dabrowska

    x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
    with pytest.raises(ValueError, match="points 'x' must have two"):
        Dabrowska.fit(x).sf(np.ones((3, 3)))


def test_tau_cb_counts_the_refits_with_no_tau():
    # A small region: a resample with at most one pair in it has no tau.
    x = np.array([[1.0, 1.5], [2.0, 2.5], [3.0, 1.0], [4.0, 4.0]])
    x = np.vstack([x, [[5.0, 6.0], [6.0, 5.0], [7.0, 8.0], [8.0, 7.0]]])
    model = Dabrowska.fit(x)
    with pytest.warns(UserWarning, match=r"In \d+ of the 50 bootstrap refits"):
        model.kendall_tau_cb(t1_max=2.5, t2_max=2.6, n_boot=50, random_state=0)


def test_issue_1657_tau_cb_wald_refusal_gives_the_reason():
    # No closed-form variance exists for the plug-in tau of the surface
    # (those of Oakes 1982 and Wang and Wells 2000 are of other
    # estimators): the refusal says so and names the bootstrap.
    x = np.array([[1.0, 2.0], [2.0, 1.0], [3.0, 4.0], [4.0, 3.0]])
    model = Dabrowska.fit(x)
    with pytest.raises(ValueError) as error:
        model.kendall_tau_cb(method="wald")
    message = str(error.value)
    assert "kendall_tau_cb has no Wald bound: no closed-form variance " in (
        message
    )
    assert "Kendall's tau of the Dabrowska estimate" in message
    assert "Use method='bootstrap' (the case bootstrap" in message
    assert "not built" not in message
    with pytest.raises(ValueError, match="no likelihood to profile"):
        model.kendall_tau_cb(method="lr")
