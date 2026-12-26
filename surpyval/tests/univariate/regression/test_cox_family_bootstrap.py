"""``method='bootstrap'`` on the Cox family's curves (#1637): CoxPH,
CoxAalen (``cb`` and ``param_cb``), AalenAdditive, LandmarkCox,
the recurrent Cox models' ``cif_cb`` and CauseSpecificAndersenGill's
``cif_cb`` and ``total_cif_cb``.

Each bootstrap is checked against the public ``fit`` of the units each
resample draws, on the same stream of random numbers, read by the rules
of ``proportional_hazards._cox_bootstrap``: a refit's value is missing
past its own last observed time, and where the covariates use a
coefficient it could not estimate. The refits against R are in
``surpyval/tests/reference/test_cox_bootstrap.py``.
"""

import warnings

import numpy as np
import pytest

from surpyval import AalenAdditive, CoxAalen, CoxPH, LandmarkCox
from surpyval.datasets import load_rossi_static
from surpyval.recurrent import AndersenGill, CauseSpecificAndersenGill
from surpyval.utils.linalg import bootstrap_quantile
from surpyval.utils.no_maximum import fit_anyway
from surpyval.utils.weights import WeightedRefusal


def _percentile(draws, alpha_ci=0.05):
    draws = np.asarray(draws, dtype=float)
    return np.stack(
        [
            bootstrap_quantile(draws, alpha_ci / 2, nan_skip=True),
            bootstrap_quantile(draws, 1 - alpha_ci / 2, nan_skip=True),
        ],
        axis=-1,
    )


def _rossi(rows=120):
    df = load_rossi_static().iloc[:rows]
    x = df["week"].values.astype(float)
    return x, 1 - df["arrest"].values, df


T = np.array([10.0, 30.0, 52.0])


def _hand(model, rs, seed, n_boot, value):
    """``value(rows)`` of the public fit of each resample's rows, on the
    engine's stream."""
    rng = np.random.default_rng(seed)
    # (a resample with no maximum is kept at its limit, as the engine does)
    with warnings.catch_warnings(), fit_anyway():
        warnings.simplefilter("ignore")
        return [value(rs.draw(rng).drawn) for _ in range(n_boot)]


# -- CoxPH -------------------------------------------------------------------


@pytest.mark.parametrize("strata", [False, True])
def test_coxph_bootstrap_is_the_hand_refits_percentiles(strata):
    x, c, df = _rossi()
    cols = ["age", "prio"] if strata else ["fin", "age", "prio"]
    Z = df[cols].values.astype(float)
    s = df["fin"].values if strata else None
    z = [25, 3] if strata else [1, 25, 3]
    kw = dict(stratum=1) if strata else {}
    model = CoxPH.fit(x, Z, c=c, strata=s)

    def value(rows):
        fit = CoxPH.fit(
            x[rows], Z[rows], c=c[rows], strata=None if s is None else s[rows]
        )
        last = x[rows][s[rows] == 1].max() if strata else x[rows].max()
        if strata and 1 not in fit.strata_labels:
            return np.full(T.size, np.nan)
        out = fit.sf(np.minimum(T, x.max()), z, **kw)
        return np.where(np.minimum(T, x.max()) > last, np.nan, out)

    from surpyval.univariate.regression.proportional_hazards import (
        _cox_bootstrap,
    )

    draws = _hand(model, _cox_bootstrap.cox_resampling(model), 4, 40, value)
    got = model.cb(T, z, method="bootstrap", n_boot=40, random_state=4, **kw)
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-10)


def test_an_unestimated_coefficient_is_missing_only_where_used():
    # A binary covariate with one unit at 1: a resample without it cannot
    # estimate its coefficient. Those refits are kept and counted; their
    # curve at z = 0 is in the bounds, and at z = 1 is missing.
    x = np.arange(1.0, 15.0)
    c = np.array([0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0])
    v = np.array(
        [
            0.3,
            -1.2,
            0.8,
            0.1,
            -0.4,
            1.5,
            -0.9,
            0.6,
            0.2,
            -0.3,
            1.1,
            -0.7,
            0.4,
            -0.1,
        ]
    )
    Z = np.column_stack([v, np.eye(14)[3]])
    model = CoxPH.fit(x, Z, c=c)
    kw = dict(method="bootstrap", n_boot=60, random_state=1)
    from surpyval.univariate.regression.proportional_hazards import (
        _cox_bootstrap,
    )

    rs = _cox_bootstrap.cox_resampling(model)
    rng = np.random.default_rng(1)
    without = sum(rs.draw(rng).counts[3] == 0 for _ in range(60))
    assert without > 0
    for z1 in (0.0, 1.0):
        with pytest.warns(UserWarning, match="by coefficient") as caught:
            out = model.cb(5.0, [0.2, z1], **kw)
        message = [
            str(w.message)
            for w in caught
            if "by coefficient" in str(w.message)
        ][0]
        assert f"1 ({without})" in message
        assert np.all(np.isfinite(out))

    def value(rows):
        fit = CoxPH.fit(x[rows], Z[rows], c=c[rows])
        out = fit.sf(np.array([5.0]), [0.2, 1.0])
        if np.isnan(fit.params[1]) or 5.0 > x[rows].max():
            return np.full(1, np.nan)
        return out

    draws = _hand(model, rs, 1, 60, value)
    assert int(np.isnan(np.asarray(draws)).sum()) >= without
    np.testing.assert_allclose(
        model.cb(5.0, [0.2, 1.0], **kw), _percentile(draws)[0], rtol=1e-10
    )


# -- CoxAalen and Aalen ------------------------------------------------------


def test_cox_aalen_bootstrap_is_the_hand_refits_percentiles():
    x, c, df = _rossi()
    Z = df[["fin", "age", "prio"]].values.astype(float)
    model = CoxAalen.fit(x, Z, c=c, additive=[0])
    fits = []

    def value(rows):
        fit = CoxAalen.fit(x[rows], Z[rows], c=c[rows], additive=[0])
        fits.append(fit.beta)
        q = np.minimum(T, x.max())
        out = fit.sf(q, [1, 25, 3])
        return np.where(q > x[rows].max(), np.nan, out)

    draws = _hand(model, model._resampling(), 6, 30, value)
    got = model.cb(
        T, [1, 25, 3], method="bootstrap", n_boot=30, random_state=6
    )
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-10)
    beta = model.param_cb(method="bootstrap", n_boot=30, random_state=6)
    np.testing.assert_allclose(beta, _percentile(fits), rtol=1e-10)
    np.testing.assert_allclose(
        model.param_cb(
            "coef_1", method="bootstrap", n_boot=30, random_state=6
        ),
        beta[0],
    )


def test_aalen_bootstrap_is_the_hand_refits_percentiles():
    x, c, df = _rossi()
    Z = df[["fin", "prio"]].values.astype(float)
    model = AalenAdditive.fit(x, Z, c=c, penalizer=0.5)

    def value(rows):
        fit = AalenAdditive.fit(x[rows], Z[rows], c=c[rows], penalizer=0.5)
        q = np.minimum(T, x.max())
        return np.where(q > x[rows].max(), np.nan, fit.Hf(q, [1, 3]))

    draws = _hand(model, model._resampling(), 2, 30, value)
    got = model.cb(
        T, [1, 3], on="Hf", method="bootstrap", n_boot=30, random_state=2
    )
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-10)


# -- LandmarkCox -------------------------------------------------------------


def test_landmark_bootstrap_draws_units_and_refits_the_landmark_model():
    from surpyval import SurpyvalData
    from surpyval.univariate.regression.proportional_hazards._cox_bootstrap import (  # noqa: E501
        last_time,
    )

    rng = np.random.default_rng(1)
    z = rng.binomial(1, 0.5, 150).astype(float)
    t = rng.weibull(1.5, 150) * 4 * np.exp(-0.5 * z)
    x, c = np.minimum(t, 6), (t > 6).astype(int)
    life = SurpyvalData(x=x, c=c, Z=z[:, None])
    model = LandmarkCox.fit(life, at=[0, 1, 2], horizon=2, degree=1)
    q = np.array([1.5, 2.5])

    def value(units):
        sub = SurpyvalData(x=x[units], c=c[units], Z=z[units][:, None])
        fit = LandmarkCox.fit(sub, at=[0, 1, 2], horizon=2, degree=1)
        own = last_time(fit.cox, 1)
        return np.where(q > own, np.nan, fit.sf(q, [1], s=1))

    draws = _hand(model, model._resampling(), 3, 25, value)
    got = model.cb(q, [1], s=1, method="bootstrap", n_boot=25, random_state=3)
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-10)


# -- the recurrent Cox models ------------------------------------------------

X_R = [5, 9, 12, 3, 6, 8, 12, 7, 12, 2, 4, 9, 12]
I_R = [1, 1, 1, 2, 2, 2, 2, 3, 3, 4, 4, 4, 4]
C_R = [0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1]
Z_R = [0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1]


def _recurrent(k=4):
    """``k`` copies of the four items, as items 1 to 4k."""
    x = np.tile(X_R, k).astype(float)
    i = np.concatenate([np.asarray(I_R) + 4 * j for j in range(k)])
    return x, i, np.tile(C_R, k), np.tile(Z_R, k).astype(float)


def _rows_of(i, drawn):
    """The rows of the items drawn (codes in sorted order of the ids),
    each copy a new item."""
    ids = np.unique(i)
    rows, new = [], []
    for copy, code in enumerate(drawn):
        here = np.flatnonzero(i == ids[code])
        rows.extend(here)
        new.extend([copy] * here.size)
    return np.asarray(rows), np.asarray(new)


def test_andersen_gill_bootstrap_draws_items():
    x, i, c, Z = _recurrent()
    model = AndersenGill.fit(x, Z, i=i, c=c)
    q = np.array([4.0, 8.0, 11.0])

    def value(drawn):
        rows, new = _rows_of(i, drawn)
        fit = AndersenGill.fit(x[rows], Z[rows], i=new, c=c[rows])
        return np.where(q > x[rows].max(), np.nan, fit.cif(q, [1]))

    from surpyval.univariate.regression.proportional_hazards import (
        _cox_bootstrap,
    )

    rs = _cox_bootstrap.cox_resampling(
        model.cox, np.unique(model._cluster, return_inverse=True)[1].ravel()
    )
    draws = _hand(model, rs, 5, 30, value)
    got = model.cif_cb(q, [1], method="bootstrap", n_boot=30, random_state=5)
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-10)


def test_cause_specific_total_draws_the_same_items_for_every_type():
    x, i, c, Z = _recurrent()
    e = np.tile(
        ["a", "b", None, "a", "a", "b", None, "b", None, "a", "b", "a", None],
        4,
    ).astype(object)
    model = CauseSpecificAndersenGill.fit(x, Z, i=i, c=c, e=e)
    q = np.array([4.0, 8.0, 11.0])
    # The items are coded across the types by their labels as text, in
    # sorted order.
    ids = sorted(np.unique(i).astype(str))

    def value(drawn):
        codes = [int(ids[k]) for k in drawn]
        rows, new = _rows_of(i, [list(np.unique(i)).index(v) for v in codes])
        fit = CauseSpecificAndersenGill.fit(
            x[rows], Z[rows], i=new, c=c[rows], e=e[rows]
        )
        return np.where(q > x[rows].max(), np.nan, fit.total_cif(q, [1]))

    rng = np.random.default_rng(7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = [
            value(rng.integers(0, len(ids), size=len(ids))) for _ in range(20)
        ]
    got = model.total_cif_cb(
        q, [1], method="bootstrap", n_boot=20, random_state=7
    )
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-10)
    one = model.cif_cb(
        q, [1], "a", method="bootstrap", n_boot=20, random_state=7
    )
    assert one.shape == (3, 2)


# -- refusals ----------------------------------------------------------------


def test_refusals():
    x, c, df = _rossi()
    Z = df[["fin", "prio"]].values.astype(float)
    cox = CoxPH.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="no likelihood-ratio bound"):
        cox.cb(T, [1, 3], method="lr")
    with pytest.raises(ValueError, match="n_boot is for method='bootstrap'"):
        cox.cb(T, [1, 3], n_boot=10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weighted = CoxPH.fit(x, Z, c=c, w=np.linspace(1, 2, x.size))
    with pytest.raises(WeightedRefusal, match="method='wald'"):
        weighted.cb(T, [1, 3], method="bootstrap")
    restored = type(cox).from_dict(cox.to_dict())
    with pytest.raises(ValueError, match="does not keep"):
        restored.cb(T, [1, 3], method="bootstrap")
    aalen = AalenAdditive.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="no likelihood-ratio bound"):
        aalen.cb(T, [1, 3], method="lr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aalen_w = AalenAdditive.fit(x, Z, c=c, w=np.linspace(1, 2, x.size))
    with pytest.raises(WeightedRefusal, match="method='wald'"):
        aalen_w.cb(T, [1, 3], method="bootstrap")
    ca = CoxAalen.fit(x, Z, c=c, additive=[0])
    with pytest.raises(ValueError, match="no likelihood-ratio bound"):
        ca.param_cb(method="lr")
    with pytest.raises(ValueError, match="random_state is for"):
        ca.param_cb(random_state=1)


def test_review_cases():
    x, c, df = _rossi()
    Z = df[["fin", "prio"]].values.astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        weighted = CoxPH.fit(x, Z, c=c, w=np.linspace(1, 2, x.size))
        aalen_w = AalenAdditive.fit(x, Z, c=c, w=np.linspace(1, 2, x.size))
        strata_pen = CoxPH.fit(
            x, Z, c=c, strata=df["age"].values > 25, penalizer=0.1
        )
    # The default (None) is the Wald bound, which a weighted fit has.
    assert weighted.cb(T, [1, 3], method=None).shape == (3, 2)
    assert aalen_w.cb(T, [1, 3], method=None).shape == (3, 2)
    # A stratified penalised fit has its bootstrap (#1745).
    assert strata_pen.cb(
        T, [1, 3], stratum=True, method="bootstrap", n_boot=10, random_state=1
    ).shape == (3, 2)
    # Times and covariate rows of different counts: the paired-rows refusal.
    cox = CoxPH.fit(x, Z, c=c)
    with pytest.raises(ValueError, match="3 covariate rows for 2 times"):
        cox.cb([10.0, 20.0], [[1, 3], [0, 2], [1, 1]], method="bootstrap")


def test_a_column_the_model_itself_cannot_estimate_is_taken_as_0():
    # The model predicts with an aliased column as 0, and so does every
    # refit: the bootstrap is not missing there, and nothing is counted.
    x, c, df = _rossi()
    Z = df[["fin", "prio"]].values.astype(float)
    Z2 = np.column_stack([Z, 2 * Z[:, 0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxPH.fit(x, Z2, c=c)
    assert np.isnan(model.params[2])
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        # (so few refits warn that they are few)
        warnings.filterwarnings("ignore", message=".*refits are few")
        got = model.cb(
            30.0, [1, 3, 2], method="bootstrap", n_boot=30, random_state=1
        )
    assert np.all(np.isfinite(got))


def test_wlw_event_number_no_item_drawn_reached_is_missing():
    from surpyval.recurrent import WeiLinWeissfeld

    x, i, c, Z = _recurrent(10)
    # One item with a fifth event: the event numbers run to 5.
    x = np.r_[x, 13.0, 14.0]
    i = np.r_[i, 1, 1]
    c = np.r_[c, 0, 1]
    Z = np.r_[Z, 0.0, 0.0]
    c[2] = 0
    order = np.lexsort((x, i))
    x, i, c, Z = x[order], i[order], c[order], Z[order]
    # (every event has the highest covariate of the items at risk of the same
    # event number: refused, but for a caller that wants the fit)
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = WeiLinWeissfeld.fit(x, Z, i=i, c=c)
    k = max(model.strata)

    def value(drawn):
        rows, new = _rows_of(i, drawn)
        try:
            fit = WeiLinWeissfeld.fit(x[rows], Z[rows], i=new, c=c[rows])
        except ValueError:
            return np.nan
        if k not in fit.strata:
            return np.nan
        if 12.0 > x[rows].max():
            return np.nan
        return fit.cif(12.0, [1], k)

    from surpyval.univariate.regression.proportional_hazards import (
        _cox_bootstrap,
    )

    rs = _cox_bootstrap.cox_resampling(
        model.cox, np.unique(model._cluster, return_inverse=True)[1].ravel()
    )
    draws = np.asarray(_hand(model, rs, 3, 40, value), dtype=float)
    assert np.isnan(draws).sum() > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.cif_cb(
            12.0, [1], stratum=k, method="bootstrap", n_boot=40, random_state=3
        )
    np.testing.assert_allclose(got, _percentile(draws[:, None])[0], rtol=1e-10)


# -- the fit's own options, penalised, Firth and time-varying fits (#1745) ---


def _cox_bootstrap():
    from surpyval.univariate.regression.proportional_hazards import (
        _cox_bootstrap,
    )

    return _cox_bootstrap


@pytest.mark.parametrize(
    "options",
    [
        {"tol": 1e-4},
        {"penalizer": 0.1, "l1_ratio": 0.5},
        {"penalizer": np.array([0.0, 0.2, 0.1]), "standardise": False},
        {"firth": True},
    ],
    ids=["tol", "elastic-net", "ridge-per-coefficient", "firth"],
)
def test_a_refit_is_the_fit_with_its_own_options(options):
    x, c, df = _rossi()
    Z = df[["fin", "age", "prio"]].values.astype(float)
    z = [1, 25, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxPH.fit(x, Z, c=c, **options)
    rs = _cox_bootstrap().cox_resampling(model)
    # the whole sample, refitted, is the model
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        whole = rs.refit(
            __import__("surpyval._bootstrap", fromlist=["Resample"]).Resample(
                np.ones(x.size, dtype=np.int64), np.arange(x.size)
            )
        )
    np.testing.assert_array_equal(whole.params, model.params)

    def value(rows):
        fit = CoxPH.fit(x[rows], Z[rows], c=c[rows], **options)
        out = fit.sf(np.minimum(T, x.max()), z)
        return np.where(np.minimum(T, x.max()) > x[rows].max(), np.nan, out)

    draws = _hand(model, rs, 3, 30, value)
    got = model.cb(T, z, method="bootstrap", n_boot=30, random_state=3)
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-6)


def _start_stop():
    """The first 60 Rossi subjects split at mid-follow-up, ``prio`` one
    higher in the second half."""
    x, c, df = _rossi(60)
    k = x.size
    i = np.repeat(np.arange(k), 2)
    xl = np.column_stack([np.zeros(k), x / 2]).ravel()
    xr = np.column_stack([x / 2, x]).ravel()
    cc = np.column_stack([np.ones(k, int), c]).ravel()
    Z = np.repeat(df[["fin", "prio"]].values.astype(float), 2, axis=0)
    Z[1::2, 1] += 1
    return i, xl, xr, cc, Z


@pytest.mark.parametrize("options", [{}, {"penalizer": 0.1}])
def test_a_time_varying_fit_draws_its_subjects(options):
    i, xl, xr, c, Z = _start_stop()
    z = [1, 3]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxPH.fit_tvc(i, xl, xr, c, Z, **options)
    rs = _cox_bootstrap().cox_resampling(model)
    assert rs.units is not None

    def value(drawn):
        # each drawn subject with all its rows, a subject drawn twice two
        rows = [np.flatnonzero(i == s) for s in drawn]
        keep = np.concatenate(rows)
        ident = np.repeat(np.arange(len(rows)), [r.size for r in rows])
        fit = CoxPH.fit_tvc(
            ident, xl[keep], xr[keep], c[keep], Z[keep], **options
        )
        last = xr[keep].max()
        out = fit.sf(np.minimum(T, xr.max()), z)
        return np.where(np.minimum(T, xr.max()) > last, np.nan, out)

    draws = _hand(model, rs, 5, 25, value)
    got = model.cb(T, z, method="bootstrap", n_boot=25, random_state=5)
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-6)


def _late_entries():
    # one unit enters at 0, the other 39 at 5: before 5 only it is at risk
    rng = np.random.default_rng(11)
    Z = rng.normal(size=(40, 1))
    x = 5.0 + rng.exponential(10.0, 40) * np.exp(-0.5 * Z[:, 0])
    x[0] = 30.0
    tl = np.full(40, 5.0)
    tl[0] = 0.0
    c = (rng.uniform(size=40) < 0.2).astype(int)
    return x, tl, c, Z


def test_a_time_before_a_refit_s_earliest_entry_is_missing():
    x, tl, c, Z = _late_entries()
    model = CoxPH.fit(x, Z, c=c, tl=tl)
    q = np.array([2.0, 10.0])
    rs = _cox_bootstrap().cox_resampling(model)

    def value(rows):
        fit = CoxPH.fit(x[rows], Z[rows], c=c[rows], tl=tl[rows])
        out = np.asarray(fit.sf(q, [0.0]), dtype=float)
        out = np.where(q < tl[rows].min(), np.nan, out)
        return np.where(q > x[rows].max(), np.nan, out)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        draws = np.array(_hand(model, rs, 2, 40, value))
    late = int(np.isnan(draws[:, 0]).sum())
    assert 0 < 2 * late <= 40
    with pytest.warns(UserWarning, match=f"earliest entry.*2 \\({late} of"):
        got = model.cb(q, [0.0], method="bootstrap", n_boot=40, random_state=2)
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-10)


def test_a_time_most_refits_have_not_reached_is_refused():
    x, tl, c, Z = _late_entries()
    model = CoxPH.fit(x, Z, c=c, tl=tl)
    rs = _cox_bootstrap().cox_resampling(model)
    # a seed on which more than half of 6 refits miss the unit entering at 0
    for seed in range(200):
        rng = np.random.default_rng(seed)
        missing = sum(0 not in rs.draw(rng).drawn for _ in range(6))
        if 2 * missing > 6:
            break
    else:
        raise AssertionError("no seed in 0-199 builds the scenario")
    with pytest.warns(UserWarning, match="refused"):
        got = model.cb(
            [2.0, 10.0],
            [0.0],
            method="bootstrap",
            n_boot=6,
            random_state=seed,
        )
    assert np.isnan(got[0]).all()
    assert np.isfinite(got[1]).all()


def test_a_counted_subject_is_that_many_units():
    # Subjects with n = 3 bootstrap as three subjects each of n = 1: the
    # same units, in the same order, so the same resamples on a seed.
    i, xl, xr, c, Z = _start_stop()
    k = 3
    counted = np.full(i.size, float(k))
    expanded_rows = np.concatenate(
        [np.flatnonzero(i == s) for s in np.unique(i) for _ in range(k)]
    )
    ids = np.repeat(np.arange(np.unique(i).size * k), 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CoxPH.fit_tvc(i, xl, xr, c, Z, n=counted)
        plain = CoxPH.fit_tvc(
            ids,
            xl[expanded_rows],
            xr[expanded_rows],
            c[expanded_rows],
            Z[expanded_rows],
        )
    np.testing.assert_allclose(model.params, plain.params, rtol=1e-8)
    kw = dict(method="bootstrap", n_boot=20, random_state=8)
    np.testing.assert_allclose(
        model.cb(T, [1, 3], **kw), plain.cb(T, [1, 3], **kw), rtol=1e-6
    )


def test_a_stratified_firth_fit_has_its_bootstrap():
    x, c, df = _rossi()
    Z = df[["age", "prio"]].values.astype(float)
    s = df["fin"].values
    model = CoxPH.fit(x, Z, c=c, strata=s, firth=True)
    rs = _cox_bootstrap().cox_resampling(model)

    def value(rows):
        fit = CoxPH.fit(
            x[rows], Z[rows], c=c[rows], strata=s[rows], firth=True
        )
        if 1 not in fit.strata_labels:
            return np.full(T.size, np.nan)
        last = x[rows][s[rows] == 1].max()
        q = np.minimum(T, x[s == 1].max())
        return np.where(q > last, np.nan, fit.sf(q, [25, 3], 1))

    draws = _hand(model, rs, 6, 25, value)
    got = model.cb(
        T, [25, 3], stratum=1, method="bootstrap", n_boot=25, random_state=6
    )
    np.testing.assert_allclose(got, _percentile(draws), rtol=1e-6)


def test_a_time_more_than_half_the_refits_miss_is_refused(monkeypatch):
    # The engine's past-half rule (#1752), on resamples given, not drawn:
    # a refit's curve is missing past its own last time, and 4 of 7 leave
    # out the last unit (14), more than half: the bound at 13.5 is
    # refused (nan). At 5 every refit has a value, and its bound is the
    # hand refits'.
    from surpyval.tests._helpers import script_resamples, without

    x = np.arange(1.0, 15.0)
    c = np.array([0, 1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0])
    v = np.array(
        [0.3, -1.2, 0.8, 0.1, -0.4, 1.5, -0.9, 0.6, 0.2, -0.3, 1.1, -0.7]
        + [0.4, -0.1]
    )
    Z = v[:, None]
    t = np.array([5.0, 13.5])
    model = CoxPH.fit(x, Z, c=c)
    resamples = without(13, 14, n_with=3, n_without=4)
    draws = []
    for rows in resamples:
        out = CoxPH.fit(x[rows], Z[rows], c=c[rows]).sf(t, [0.2])
        draws.append(np.where(t > x[rows].max(), np.nan, out))
    draws = np.array(draws)
    np.testing.assert_array_equal(np.isnan(draws).sum(axis=0), [0, 4])
    script_resamples(monkeypatch, resamples)
    with pytest.warns(UserWarning, match="4 of 7"):
        got = model.cb(t, [0.2], method="bootstrap", n_boot=7, random_state=0)
    assert np.all(np.isnan(got[1]))
    np.testing.assert_allclose(got[0], _percentile(draws)[0], rtol=1e-10)
