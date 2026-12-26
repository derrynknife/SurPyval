"""The robust bounds on the curves of the semi-parametric recurrent-event
regressions, and their simulation.

The bounds' variance is the infinitesimal jackknife over items: each
item's term is the derivative of ``cif(t, Z)`` in the weight of the
item's rows. It is checked against that definition, by central
differences of a weighted refit written here from the weighted partial
likelihood (each stratum's ``WeightedCox``, Newton's method on their
sum, each stratum's own baseline), and, with no covariate effect, against
the Lawless-Nadeau robust variance of the MCF. Coverage under
over-dispersed events is
``calibration/test_coverage_recurrent_cox.py``'s.

The draws are checked against the exact laws of the step baselines: at
each baseline time an item at risk has an event with probability
``dLambda(t | Z)``, independently of the rest.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from surpyval import NonParametricCounting
from surpyval.recurrent import (
    AndersenGill,
    PrenticeWilliamsPeterson,
    WeiLinWeissfeld,
)
from surpyval.recurrent.regression import recurrent_cox as rcm
from surpyval.recurrent.regression.recurrent_cox import RecurrentCoxModel
from surpyval.tests.reference._data import fixture
from surpyval.univariate.regression.proportional_hazards._weighted_cox import (  # noqa: E501
    WeightedCox,
)

Z_COLS = ["rx", "size", "number"]
TIMES = np.array([3.0, 10.0, 20.0, 40.0])
ROWS = [np.array([1.0, 2.0, 1.0]), np.array([2.0, 1.0, 4.0])]


def _bladder(gaps=False):
    df = pd.DataFrame(fixture("bladder2"))
    df["c"] = 1 - df["event"]
    if gaps:
        # Each subject's second row left out where it has a third: a
        # gap in observation (and, for the first rows, delayed entry
        # once the first is gone for every fifth subject).
        nth = df.groupby("id").cumcount()
        size = df.groupby("id")["id"].transform("size")
        drop = ((nth == 1) & (size >= 3)) | ((nth == 0) & (df["id"] % 5 == 0))
        df = df[~drop]
    return df


def _model(kind, ties="efron", center=False, gaps=False):
    df = _bladder(gaps)
    kw = {"tie_method": ties, "center": center}
    if kind == rcm.WLW:
        return WeiLinWeissfeld.fit_from_df(
            df, x_col="stop", i_col="id", c_col="c", Z_cols=Z_COLS, **kw
        )
    fitter = (
        AndersenGill
        if kind == rcm.ANDERSEN_GILL
        else (PrenticeWilliamsPeterson)
    )
    if kind == rcm.PWP_GAP:
        kw["time_scale"] = "gap"
    return fitter.fit_tvc_from_df(
        df,
        i_col="id",
        xl_col="start",
        xr_col="stop",
        c_col="c",
        Z_cols=Z_COLS,
        **kw,
    )


def _weighted_fit(layout, ties, w, beta):
    """The coefficients and each stratum's cumulative baseline (at Z = 0)
    of the layout's rows with weights ``w``, by Newton's method on the
    sum of the strata's weighted partial likelihoods from ``beta``."""
    strata = layout["strata"]
    codes = np.zeros(layout["x"].size) if strata is None else strata
    tl = layout["tl"]
    tl = np.zeros(layout["x"].size) if tl is None else tl
    liks = {}
    for s in np.unique(codes):
        on = codes == s
        liks[s] = WeightedCox(
            layout["x"][on],
            layout["c"][on],
            np.ones(on.sum()),
            w[on],
            tl[on],
            layout["Z"][on],
            ties,
        )
    beta = np.array(beta, dtype=float)
    for _ in range(50):
        score = sum(lik.derivatives(beta)[1] for lik in liks.values())
        info = sum(lik.derivatives(beta)[2] for lik in liks.values())
        step = np.linalg.solve(info, score)
        beta = beta + step
        if np.max(np.abs(step)) < 1e-13:
            break
    curves = {}
    for s, lik in liks.items():
        times, _, _, h0 = lik.baseline(beta)
        curves[s] = (times, np.cumsum(h0))
    return beta, curves


def _cif(beta, curves, stratum, t, z):
    times, H0 = curves[stratum]
    idx = np.searchsorted(times, t, side="right") - 1
    return np.exp(beta @ z) * np.where(idx >= 0, H0[np.maximum(idx, 0)], 0)


def _jackknife_se(model, kind, t, z, stratum, ties="efron", gaps=False):
    df = _bladder(gaps)
    rows = rcm.checked_rows(
        df["id"].values,
        df["start"].values,
        df["stop"].values,
        df["c"].values,
        df[Z_COLS].values,
    )
    layout = rcm._layout(kind, rows, None)
    np.testing.assert_array_equal(layout["cluster"], model._cluster)
    code = 1 if stratum is None else stratum
    if layout["strata"] is None:
        code = 0.0
    w = np.ones(layout["x"].size)
    beta, curves = _weighted_fit(layout, ties, w, model.params)
    np.testing.assert_allclose(beta, model.params, rtol=1e-8)
    np.testing.assert_allclose(
        _cif(beta, curves, code, t, z),
        model.cif(t, z, stratum),
        rtol=1e-8,
    )
    eps = 1e-5
    terms = []
    for item in np.unique(layout["cluster"]):
        values = []
        for sign in (1, -1):
            w = np.ones(layout["x"].size)
            w[layout["cluster"] == item] += sign * eps
            b, cv = _weighted_fit(layout, ties, w, beta)
            values.append(_cif(b, cv, code, t, z))
        terms.append((values[0] - values[1]) / (2 * eps))
    return np.sqrt(np.sum(np.square(terms), axis=0))


def _robust_se(model, t, z, stratum=None):
    H = model.cif(t, z, stratum)
    upper = model.cif_cb(
        t, z, stratum, bound="upper", bound_type="plain", alpha_ci=0.25
    )
    return (upper - H) / norm.isf(0.25)


CASES = [
    (rcm.ANDERSEN_GILL, "efron", False, False, None),
    (rcm.ANDERSEN_GILL, "breslow", False, False, None),
    (rcm.ANDERSEN_GILL, "efron", True, False, None),
    (rcm.ANDERSEN_GILL, "efron", False, True, None),
    (rcm.PWP_TOTAL, "efron", False, False, 2),
    (rcm.PWP_GAP, "breslow", False, False, 1),
    (rcm.PWP_GAP, "efron", False, True, 3),
    (rcm.WLW, "efron", False, False, 2),
]


@pytest.mark.parametrize(
    "kind, ties, center, gaps, stratum",
    CASES,
    ids=[
        f"{k}-{t}{'-center' if c else ''}{'-gaps' if g else ''}"
        for k, t, c, g, _ in CASES
    ],
)
def test_the_robust_variance_is_the_jackknife_over_items(
    kind, ties, center, gaps, stratum
):
    if kind == rcm.WLW and gaps:
        pytest.skip("the marginal model takes no gaps")
    model = _model(kind, ties, center, gaps)
    for z in ROWS:
        got = _robust_se(model, TIMES, z, stratum)
        expected = _jackknife_se(model, kind, TIMES, z, stratum, ties, gaps)
        np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_the_baseline_part_is_the_lawless_nadeau_variance():
    # With the coefficients held at 0 and Breslow's ties, an item's
    # influence on the baseline is its term of the Lawless-Nadeau robust
    # variance of the Nelson-Aalen MCF.
    from surpyval.recurrent.regression._robust_baseline import (
        baseline_influence,
    )

    x = np.array([2.0, 5, 9, 12, 3, 6, 12, 1, 4, 7, 10, 12, 8, 11])
    i = np.array([1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 4, 4])
    c = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1])
    rows = rcm.rows_from_event_times(x, np.zeros(x.size), i, c)
    t = np.array([2.5, 6.5, 9.5, 11.5])
    psi = baseline_influence(
        rows["xr"],
        rows["c"],
        np.ones(rows["xr"].size),
        rows["xl"],
        rows["Z"],
        np.zeros(1),
        np.zeros(1),
        np.zeros(1),
        "breslow",
        t,
    )
    items = np.unique(rows["i"], return_inverse=True)[1]
    per_item = np.zeros((4, t.size))
    np.add.at(per_item, items, psi)
    mcf = NonParametricCounting.fit(x, i=i, c=c)
    lo, hi = mcf.mcf_cb(
        t, bound_type="plain", alpha_ci=0.5, variance="robust"
    ).T
    np.testing.assert_allclose(
        np.sqrt(np.sum(per_item**2, axis=0)),
        (hi - lo) / 2 / norm.isf(0.25),
        rtol=1e-12,
    )


def test_bounds_shapes_scales_and_refusals():
    model = _model(rcm.ANDERSEN_GILL)
    z = ROWS[0]
    two = model.cif_cb(TIMES, z)
    assert two.shape == (4, 2)
    H = model.cif(TIMES, z)
    assert np.all((two[:, 0] < H) & (H < two[:, 1]))
    lo = model.cif_cb(TIMES, z, bound="lower", alpha_ci=0.1)
    np.testing.assert_allclose(lo, model.cif_cb(TIMES, z, alpha_ci=0.2)[:, 0])
    assert model.cif_cb(0.5, z).tolist() == [0.0, 0.0]
    # The robust bounds are wider here than the model-based ones: the
    # bladder recurrences are more alike within a patient.
    naive = model.cox.cb(TIMES, z, on="Hf", bound_type="log-log")
    assert np.all(two[:, 1] - two[:, 0] > naive[:, 1] - naive[:, 0])
    with pytest.raises(ValueError, match="bound_type"):
        model.cif_cb(TIMES, z, bound_type="log-log")
    with pytest.raises(ValueError, match="bootstrap"):
        model.cif_cb(TIMES, z, method="lr")
    pwp = _model(rcm.PWP_TOTAL)
    with pytest.raises(ValueError, match="stratum"):
        pwp.cif_cb(TIMES, z)
    x, Z, i, c = _truth_data(n=20)
    with pytest.warns(UserWarning, match="aliased"):
        aliased = AndersenGill.fit(x, np.c_[Z, np.ones(x.size)], i=i, c=c)
    with pytest.raises(ValueError, match=r"column\(s\) \[1\]"):
        aliased.cif_cb(TIMES, [0.0, 1.0])
    restored = RecurrentCoxModel.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="AndersenGill.fit"):
        restored.cif_cb(TIMES, z)


# -- simulation ---------------------------------------------------------------
def _truth_data(seed=20261130, n=300):
    """Events of ``n`` units, half with z = 1: Poisson processes with
    mean function ``0.3 t^1.2 exp(0.5 z)`` over (0, 10]."""
    rng = np.random.default_rng(seed)
    x, i, c, Z = [], [], [], []
    for k in range(n):
        z = float(k % 2)
        count = rng.poisson(0.3 * 10**1.2 * np.exp(0.5 * z))
        events = np.sort(10 * rng.random(count) ** (1 / 1.2))
        x += list(events) + [10.0]
        c += [0] * count + [1]
        i += [k] * (count + 1)
        Z += [z] * (count + 1)
    return np.array(x), np.array(Z), np.array(i), np.array(c)


@pytest.fixture(scope="module")
def truths():
    x, Z, i, c = _truth_data()
    return {
        "ag": AndersenGill.fit(x, Z, i=i, c=c),
        "pwp": PrenticeWilliamsPeterson.fit(x, Z, i=i, c=c, max_events=3),
        "gap": PrenticeWilliamsPeterson.fit(
            x, Z, i=i, c=c, time_scale="gap", max_events=3
        ),
    }


def _steps(model, z, stratum=None):
    bx, _, _ = model.cox._baseline_arrays(stratum)
    p = np.diff(np.r_[0.0, model.cif(bx, [z], stratum)])
    return bx, p


def _histories(data):
    out = {}
    for x, i, c in zip(data.x, data.i, data.c):
        if c == 0:
            out.setdefault(i, []).append(x)
    return [np.array(out.get(k, [])) for k in np.unique(data.i)]


def test_andersen_gill_draws_have_cif_as_their_mean(truths):
    model, items = truths["ag"], 4000
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        data = model.time_terminated_simulation_data(
            10.0, [1.0], items=items, random_state=1
        )
    bx, p = _steps(model, 1.0)
    assert p.max() < 1
    events = data.x[data.c == 0]
    for t in (2.0, 5.0, 8.0, 10.0):
        mean = np.sum(events <= t) / items
        on = bx <= t
        sd = np.sqrt(np.sum(p[on] * (1 - p[on])) / items)
        assert abs(mean - model.cif(t, [1.0])) < 4 * sd
    # Events fall at the baseline's times only, one per item at a time.
    assert np.isin(events, bx).all()
    assert all(np.all(np.diff(h) > 0) for h in _histories(data))
    mcf = model.time_terminated_simulation(
        10.0, [1.0], items=items, random_state=1
    )
    np.testing.assert_allclose(mcf.mcf(8.0), np.sum(events <= 8) / items)


@pytest.mark.parametrize("kind", ["pwp", "gap"])
def test_each_event_number_is_drawn_on_its_own_baseline(truths, kind):
    model, items = truths[kind], 4000
    data = model.time_terminated_simulation_data(
        1e6, [0.0], items=items, random_state=2
    )
    hist = _histories(data)
    assert max(len(h) for h in hist) <= max(model.strata)
    # The first event: survival the product of (1 - p) over stratum 1
    bx, p = _steps(model, 0.0, 1)
    first = np.array([h[0] if h.size else np.inf for h in hist])
    for t in (1.0, 3.0, 6.0):
        S = np.prod(1 - p[bx <= t])
        got = np.mean(first > t)
        assert abs(got - S) < 4 * np.sqrt(S * (1 - S) / items)
    # The second, given the first: by age for total time, from the first
    # event for gap time; checked at a time past the first's.
    bx2, p2 = _steps(model, 0.0, 2)
    had = [h for h in hist if h.size]
    if kind == "gap":
        second = np.array([h[1] - h[0] if h.size > 1 else np.inf for h in had])
        for g in (1.0, 3.0):
            S = np.prod(1 - p2[bx2 <= g])
            got = np.mean(second > g)
            assert abs(got - S) < 4 * np.sqrt(S * (1 - S) / len(had))
    else:
        early = [h for h in had if h[0] <= 2.0]
        later = np.array([h[1] if h.size > 1 else np.inf for h in early])
        # P(no second event by 6 | first at s): survival from s to 6
        S = np.mean(
            [np.prod(1 - p2[(bx2 > h[0]) & (bx2 <= 6.0)]) for h in early]
        )
        got = np.mean(later > 6.0)
        assert abs(got - S) < 4 * np.sqrt(S * (1 - S) / len(early))


def test_a_refit_to_the_draws_recovers_the_model(truths):
    # Draws from a step baseline are tied at its times; Breslow's
    # estimating equation is unbiased for them (DECISIONS.md).
    model = truths["ag"]
    parts = []
    for k, z in enumerate((0.0, 1.0)):
        d = model.time_terminated_simulation_data(
            10.0, [z], items=600, random_state=10 + k
        )
        parts.append((d.x, d.i + 1000 * k, d.c, np.full(d.x.size, z)))
    x, i, c, Z = (np.concatenate(p) for p in zip(*parts))
    refit = AndersenGill.fit(x, Z, i=i, c=c, tie_method="breslow")
    se = refit.standard_errors()
    assert abs(refit.params[0] - model.params[0]) < 4 * se[0]
    t = np.array([3.0, 7.0])
    lo, hi = refit.cif_cb(t, [1.0], alpha_ci=1e-4).T
    truth = model.cif(t, [1.0])
    assert np.all((lo < truth) & (truth < hi))


def test_draws_are_reproducible(truths):
    model = truths["pwp"]

    def draw(seed):
        return model.time_terminated_simulation_data(
            10.0, [1.0], items=20, random_state=seed
        ).x

    np.testing.assert_array_equal(draw(5), draw(5))
    np.testing.assert_array_equal(draw(5), draw(np.random.default_rng(5)))
    np.random.seed(3)
    a = draw(None)
    np.random.seed(3)
    np.testing.assert_array_equal(a, draw(None))


def test_a_step_above_one_is_certain_and_warns():
    # The conformance fixture: each event number's baseline is from at
    # most three items, so some steps exceed 1 at z = 0.
    from surpyval.tests.conformance.registry_fixtures import recurrent_data

    d = recurrent_data(True)
    model = PrenticeWilliamsPeterson.fit(d["x"], d["Z"], i=d["i"], c=d["c"])
    with pytest.warns(UserWarning, match=r"above 1.*falls short of cif"):
        model.time_terminated_simulation_data(60.0, [0.0], items=5)


def test_simulation_refusals(truths):
    model = truths["ag"]
    x, Z, i, c = _truth_data(n=20)
    wlw = WeiLinWeissfeld.fit(x, Z, i=i, c=c, max_events=2)
    with pytest.raises(NotImplementedError, match="PrenticeWilliamsPeterson"):
        wlw.time_terminated_simulation_data(10.0, [0.0])
    with pytest.raises(NotImplementedError, match="marginal"):
        wlw.time_terminated_simulation(10.0, [0.0])
    for T in (0, -1.0, np.inf, "10", True):
        with pytest.raises(ValueError, match="`T`"):
            model.time_terminated_simulation_data(T, [0.0])
    for items in (0, 2.5, True):
        with pytest.raises(ValueError, match="`items`"):
            model.time_terminated_simulation_data(10.0, [0.0], items=items)
    with pytest.raises(ValueError, match="one covariate row"):
        model.time_terminated_simulation_data(10.0, [[0.0], [1.0]])
    with pytest.raises(ValueError, match="missing"):
        model.time_terminated_simulation_data(10.0, [np.nan])


def test_the_standard_errors_beside_an_aliased_column():
    # The others' are those of the fit without the column, by whichever
    # model; they were all nan.
    x, Z, i, c = _truth_data(n=20)
    more = np.cos(np.asarray(i, float))
    for fitter in (AndersenGill, PrenticeWilliamsPeterson, WeiLinWeissfeld):
        want = fitter.fit(x, np.c_[Z, more], i=i, c=c)
        with pytest.warns(UserWarning, match="aliased"):
            got = fitter.fit(x, np.c_[Z, 2 * Z, more], i=i, c=c)
        assert np.isfinite(want.covariance()).all()
        keep = np.ix_([0, 2], [0, 2])
        np.testing.assert_allclose(
            got.covariance()[keep], want.covariance(), rtol=1e-9
        )
        assert np.isnan(got.covariance()[1]).all()
        assert np.isnan(got.covariance()[:, 1]).all()
        np.testing.assert_allclose(
            got.param_cb("coef_2"), want.param_cb("coef_1"), rtol=1e-9
        )
