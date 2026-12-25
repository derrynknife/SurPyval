"""DiscreteTimeRegression with covariates that change over the counts:
``fit_tvc`` and the predictions along a path.

Checked against what they reduce to: the plain fit where the covariates do
not change, ``BinomialRegression`` on person-period rows written out here,
the product of the hazards count by count, a likelihood maximised here on
a line, and refits of resampled units by the public fitter. Then the rows
refused, saving, and recovery of a known truth.
"""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import surpyval as sp
from surpyval import (
    BinomialRegression,
    CovariatePath,
    DiscreteTimeRegression,
    StepSchedule,
)

pytestmark = pytest.mark.filterwarnings("ignore:.*bootstrap refits are few")
LINKS = ("cloglog", "logit", "probit")
BASELINES = ("free", "constant", "log")
EACH = [(link, b) for link in LINKS for b in BASELINES]


def _lives(n=60, seed=11):
    """Lives in counts with a covariate that switches on after a random
    count and one that does not change, some entering late, as
    ``(i, xl, xr, c, Z)`` start-stop rows."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n):
        switch = int(rng.integers(1, 7))
        entry = int(rng.integers(0, 3)) if u % 4 == 0 else 0
        load = round(float(rng.normal()), 2)
        last = int(rng.integers(5, 12))
        x, c = last, 1
        for k in range(entry + 1, last + 1):
            on = float(k > switch)
            p = -np.expm1(-np.exp(-2.6 + 0.9 * on + 0.4 * load))
            if rng.uniform() < p:
                x, c = k, 0
                break
        if entry < switch < x:
            rows.append((u, entry, switch, 1, 0.0, load))
            rows.append((u, switch, x, c, 1.0, load))
        else:
            rows.append((u, entry, x, c, float(entry >= switch), load))
    a = np.array(rows, dtype=float)
    return a[:, 0].astype(int), a[:, 1], a[:, 2], a[:, 3].astype(int), a[:, 4:]


ROWS = _lives()


def _person_periods(i, xl, xr, c, Z):
    """One row a unit and count at risk, written out one by one."""
    k, y, z = [], [], []
    for u, lo, hi, cens, row in zip(i, xl, xr, c, Z):
        for count in range(int(lo) + 1, int(hi) + 1):
            k.append(count)
            y.append(int(cens == 0 and count == hi))
            z.append(row)
    return np.array(k, float), np.array(y), np.array(z)


@pytest.fixture(scope="module", params=EACH, ids=lambda p: "-".join(p))
def model(request):
    link, baseline = request.param
    return DiscreteTimeRegression.fit_tvc(*ROWS, link=link, baseline=baseline)


# -- what it reduces to ------------------------------------------------------


def _split(x, c, tl, Z, seed):
    """Each life cut into rows at random counts, its covariates as they
    are."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(x.size):
        inside = np.arange(tl[u] + 1, x[u])
        cuts = inside[rng.uniform(size=inside.size) < 0.5]
        edges = np.r_[tl[u], cuts, x[u]]
        for a, b in zip(edges[:-1], edges[1:]):
            rows.append((u, a, b, c[u] if b == x[u] else 1, *Z[u]))
    a = np.array(rows, dtype=float)
    return a[:, 0].astype(int), a[:, 1], a[:, 2], a[:, 3].astype(int), a[:, 4:]


def _fixed(seed=5):
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.integers(0, 2, 50), rng.normal(3.0, 2.0, 50)])
    life = rng.geometric(-np.expm1(-np.exp(-2.2 + 0.7 * Z[:, 0])))
    cens = rng.integers(4, 11, 50)
    x = np.minimum(life, cens).astype(float)
    tl = np.where(x > 3, rng.integers(0, 3, 50), 0).astype(float)
    return x, (life > cens).astype(int), tl, Z


@pytest.mark.parametrize("link, baseline", EACH)
def test_a_covariate_that_does_not_change_gives_the_plain_fit(link, baseline):
    x, c, tl, Z = _fixed()
    how = dict(link=link, baseline=baseline)
    plain = DiscreteTimeRegression.fit(x, Z, c, tl=tl, **how)
    rows = _split(x, c, tl, Z, seed=2)
    assert rows[0].size > 1.5 * x.size
    cut = DiscreteTimeRegression.fit_tvc(*rows, **how)
    assert cut.is_tvc and not plain.is_tvc
    assert cut.parameter_names == plain.parameter_names
    assert_array_equal(cut.params, plain.params)
    assert_array_equal(cut.covariance(), plain.covariance())
    for name in ("neg_ll", "aic", "aic_c", "bic"):
        assert getattr(cut, name)() == getattr(plain, name)()


@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap", "bca"])
@pytest.mark.parametrize("baseline", BASELINES)
def test_the_bounds_of_split_rows_are_those_of_the_lives(baseline, method):
    """The bootstrap and the jackknife take a life with all its rows: the
    split rows give the draws, and so the bounds, of the lives."""
    x, c, tl, Z = _fixed()
    plain = DiscreteTimeRegression.fit(x, Z, c, tl=tl, baseline=baseline)
    cut = DiscreteTimeRegression.fit_tvc(
        *_split(x, c, tl, Z, seed=2), baseline=baseline
    )
    kw = dict(method=method)
    if method in ("bootstrap", "bca"):
        kw.update(n_boot=40, random_state=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for ask in (
            lambda m: m.param_cb("coef_1", **kw),
            lambda m: m.cb([2, 5], Z[0], **kw),
            lambda m: m.cb([2, 5], Z[0], on="hf", **kw),
        ):
            assert_allclose(ask(cut), ask(plain), rtol=1e-12)


@pytest.mark.parametrize("link, baseline", EACH)
def test_it_is_the_binomial_regression_of_the_person_periods(link, baseline):
    m = DiscreteTimeRegression.fit_tvc(*ROWS, link=link, baseline=baseline)
    k, y, Z = _person_periods(*ROWS)
    if baseline == "log":
        Z = np.column_stack([np.log(k), Z])
    elif baseline == "free":
        # The counts whose hazard is not 0 or 1, the first the intercept
        counts = np.array(
            [j for j in np.unique(k) if 0 < y[k == j].mean() < 1]
        )
        assert_array_equal(
            counts, [float(s[6:]) for s in m.parameter_names[:-2]]
        )
        use = np.isin(k, counts)
        k, y, Z = k[use], y[use], Z[use]
        Z = np.column_stack([k == j for j in counts[1:]] + [Z]).astype(float)
    glm = BinomialRegression.fit(y, np.ones(y.size), Z, link=link)
    want = glm.params.copy()
    T = np.eye(want.size)
    if baseline == "free":
        T[1 : counts.size, 0] = 1.0
    assert_allclose(m.params, T @ want, rtol=1e-8, atol=1e-10)
    assert_allclose(m.log_likelihood, glm.log_likelihood, rtol=1e-11)
    assert_allclose(
        m.covariance(), T @ glm.covariance() @ T.T, rtol=1e-7, atol=1e-9
    )
    assert_allclose(
        m.param_cb("coef_0", method="lr"),
        glm.param_cb(want.size - 2, method="lr"),
        rtol=1e-7,
    )


def test_the_likelihood_is_that_of_the_paths(model):
    """Each unit's log-likelihood from its own path: log of the hazard at
    the failure, and the survival of the counts before, given entry."""
    i, xl, xr, c, Z = ROWS
    total = 0.0
    for u in np.unique(i):
        r = np.flatnonzero(i == u)
        path = StepSchedule.from_changepoints(np.r_[0.0, xl[r[1:]]], Z[r])
        end, entry = xr[r[-1]], xl[r[0]]
        if c[r[-1]] == 0:
            total += np.log(model.hf(end, Z[r[-1]]))
            end -= 1
        total += np.log(model.sf_tvc(end, path, given=entry))
    assert_allclose(total, model.log_likelihood, rtol=1e-11)


# -- which row a count takes -------------------------------------------------


def test_the_count_of_a_change_has_the_old_covariate():
    """``(xl, xr]``: a change at count 4 leaves count 4 the old value."""
    old = DiscreteTimeRegression.fit_tvc(
        [0, 0, 1, 2],
        [0, 4, 0, 0],
        [4, 7, 3, 8],
        [1, 0, 0, 1],
        [0, 1, 0, 1],
        baseline="constant",
    )
    k, y, z = [], [], []
    for unit in (
        [(1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0)],
        [(5, 0, 1), (6, 0, 1), (7, 1, 1)],
        [(1, 0, 0), (2, 0, 0), (3, 1, 0)],
        [(count, 0, 1) for count in range(1, 9)],
    ):
        for count, failed, on in unit:
            k.append(count), y.append(failed), z.append(on)
    # one failure in 7 at Z = 0 and one in 11 at Z = 1
    off, on = np.log(-np.log1p(-1 / 7)), np.log(-np.log1p(-1 / 11))
    assert (y.count(1), z.count(0), z.count(1)) == (2, 7, 11)
    assert_allclose(old.params, [off, on - off], rtol=1e-9)
    path = StepSchedule.from_changepoints([0, 4], [0, 1])
    h = -np.diff(np.log(old.sf_tvc(np.arange(8), path)))
    assert_allclose(h[:4], -np.log(6 / 7), rtol=1e-9)
    assert_allclose(h[4:], -np.log(10 / 11), rtol=1e-9)


def test_a_change_between_two_counts_acts_from_the_next():
    i, xl, xr, c, Z = ROWS
    xl, xr = xl.copy(), xr.copy()
    meets = np.flatnonzero(i[1:] == i[:-1])
    xr[meets] += 0.5
    xl[meets + 1] += 0.5
    m = DiscreteTimeRegression.fit_tvc(i, xl, xr, c, Z)
    whole = DiscreteTimeRegression.fit_tvc(*ROWS)
    assert_array_equal(m.params, whole.params)
    # a row that covers no count says nothing, whatever its covariate
    u = meets[0]
    add = lambda v, new: np.insert(v, u + 1, new, axis=0)  # noqa: E731
    xr[u], end = xr[u] - 0.4, xr[u]
    more = DiscreteTimeRegression.fit_tvc(
        add(i, i[u]),
        add(xl, xr[u]),
        add(xr, end),
        add(c, 1),
        add(Z, [9.0, 9.0]),
    )
    assert_array_equal(more.params, whole.params)
    # along a path, by the same rule
    assert_allclose(
        whole.sf_tvc(range(9), [[0, 1], [1, 1]], xl=[0, 4.5]),
        whole.sf_tvc(range(9), [[0, 1], [1, 1]], xl=[0, 4]),
    )


def test_a_gap_is_not_at_risk():
    i, xl, xr, c, Z = ROWS
    long = np.flatnonzero((xr - xl >= 4) & (c == 1))[:5]
    assert long.size == 5
    a = [list(v) for v in (i, xl, xr, c, Z)]
    for r in long:  # (xl, xr] watched but for its second and third counts
        start = xl[r]
        a[2][r] = start + 1
        for col, new in zip(a, (i[r], start + 3, xr[r], 1, Z[r])):
            col.append(new)
    m = DiscreteTimeRegression.fit_tvc(*a, baseline="log")
    k, y, z = _person_periods(*a)
    assert k.size == _person_periods(*ROWS)[0].size - 2 * 5
    glm = BinomialRegression.fit(
        y, np.ones(y.size), np.column_stack([np.log(k), z]), link="cloglog"
    )
    assert_allclose(m.params, glm.params, rtol=1e-8)


# -- order, counts, names ----------------------------------------------------


def test_the_order_of_rows_and_units_does_not_matter():
    m = DiscreteTimeRegression.fit_tvc(*ROWS)
    order = np.random.default_rng(0).permutation(ROWS[0].size)
    mixed = DiscreteTimeRegression.fit_tvc(*[v[order] for v in ROWS])
    assert_array_equal(mixed.params, m.params)
    kw = dict(method="bootstrap", n_boot=30, random_state=1)
    assert_array_equal(
        mixed.param_cb(-2 + m.params.size, **kw),
        m.param_cb(-2 + m.params.size, **kw),
    )
    names = np.array([f"u{(7 * u) % 60}" for u in ROWS[0]])
    named = DiscreteTimeRegression.fit_tvc(names, *ROWS[1:])
    assert_allclose(named.params, m.params, rtol=1e-12)
    assert named.tvc_subject_ids.dtype.kind in "UO"


def test_counts_are_repeated_units():
    i, xl, xr, c, Z = ROWS
    times = np.random.default_rng(4).integers(0, 4, 60)
    counted = DiscreteTimeRegression.fit_tvc(i, xl, xr, c, Z, n=times[i])
    rows = [
        (u * 10 + r, *row)
        for u, *row in zip(i, xl, xr, c, Z)
        for r in range(times[u])
    ]
    repeated = DiscreteTimeRegression.fit_tvc(*map(list, zip(*rows)))
    assert_allclose(counted.params, repeated.params, rtol=1e-12)
    assert_allclose(counted.bic(), repeated.bic(), rtol=1e-12)
    assert f"Units      : {times.sum()} (" in repr(counted)
    assert f"Units      : {times.sum()} (" in repr(repeated)


def test_the_other_entry_points_give_the_same_fit():
    i, xl, xr, c, Z = ROWS
    how = dict(link="logit", baseline="log")
    want = DiscreteTimeRegression.fit_tvc(*ROWS, **how)
    df = pd.DataFrame(
        {"unit": i, "a": xl, "b": xr, "c": c, "on": Z[:, 0], "load": Z[:, 1]}
    )
    df["state"] = np.where(df.on == 1, "on", "off")
    got = DiscreteTimeRegression.fit_tvc_from_df(
        df, "unit", "a", "b", "c", Z_cols=["on", "load"], **how
    )
    assert_array_equal(got.params, want.params)
    assert got.parameter_names == ["alpha", "gamma", "on", "load"]
    path = pd.DataFrame({"load": [0.5, 0.5], "on": [0.0, 1.0]})
    ref = want.sf_tvc([2, 6], [[0, 0.5], [1, 0.5]], xl=[0, 3])
    assert_allclose(got.sf_tvc([2, 6], path, xl=[0, 3]), ref)
    form = DiscreteTimeRegression.fit_tvc_from_df(
        df, "unit", "a", "b", "c", formula="state + load", **how
    )
    assert_allclose(form.params, want.params, rtol=1e-9)
    path["state"] = ["off", "on"]
    assert_allclose(form.sf_tvc([2, 6], path, xl=[0, 3]), ref)
    frame = DiscreteTimeRegression.fit_tvc(i, xl, xr, c, df[["on", "load"]])
    assert frame.parameter_names[-2:] == ["on", "load"]
    # the timeline: each unit's rows by where they start, and its end
    last = np.r_[i[1:] != i[:-1], True]
    line = pd.DataFrame(
        {
            "unit": np.r_[i, i[last]],
            "x": np.r_[xl, xr[last]],
            "c": np.r_[np.ones(i.size), c[last]],
            "on": np.r_[Z[:, 0], np.zeros(last.sum())],
            "load": np.r_[Z[:, 1], np.zeros(last.sum())],
        }
    )
    got = DiscreteTimeRegression.fit_tvc_timeline(
        line.unit, line.x, line[["on", "load"]], line.c, **how
    )
    assert_array_equal(got.params, want.params)
    got = DiscreteTimeRegression.fit_tvc_timeline_from_df(
        line, "unit", "x", ["on", "load"], "c", **how
    )
    assert_array_equal(got.params, want.params)
    assert got.columns == ["on", "load"]


# -- what is refused ---------------------------------------------------------

GOOD = dict(
    i=[0, 0, 1, 2, 3],
    xl=[0, 2, 0, 0, 0],
    xr=[2, 5, 3, 6, 4],
    c=[1, 0, 0, 1, 0],
    Z=[0.0, 1.0, 0.0, 1.0, 1.0],
)


@pytest.mark.parametrize(
    "change, match",
    [
        (dict(xl=[0, 1, 0, 0, 0]), "overlapping"),
        (dict(c=[0, 0, 0, 1, 0]), "more than one event"),
        (dict(c=[0, 1, 0, 1, 0]), "non-final"),
        (dict(xr=[2, 5, 0, 6, 4]), "xl < xr"),
        (dict(c=[1, 2, 0, 1, 0]), "c must be 0"),
        (dict(Z=[0.0, np.nan, 0.0, 1.0, 1.0]), "Z must contain only finite"),
        (dict(xr=[2, 5.5, 3, 6, 4]), "xr must be a whole count.*unit 0"),
        (dict(xl=[0, 2, 0.5, 0, 0]), "xl must be a whole count.*unit 1"),
        (dict(xr=[2.5, 5, 3, 6, 4], xl=[0, 3, 0, 0, 0]), "xr must be a whole"),
        (dict(xl=[-1, 2, 0, 0, 0]), "xl must be 0 or more.*unit 0"),
        (dict(xl=[-np.inf, 2, 0, 0, 0]), "xl must be 0 or more"),
        (dict(n=[1, 2, 1, 1, 1]), "n must be the same on every row.*unit 0"),
        (dict(n=[0.5, 0.5, 1, 1, 1]), "n must be whole numbers"),
        (dict(n=[-1, -1, 1, 1, 1]), "n must be whole numbers"),
        (dict(n=[0, 0, 0, 0, 0]), "count weight n of 0"),
        (dict(xl=[0, 2, 0, 0]), "same length"),
        (dict(xl=["a", 2, 0, 0, 0]), "'xl' must be numbers"),
        (dict(link="log"), "link must be one of"),
        (dict(baseline="spline"), "baseline must be one of"),
        (dict(w=[1, 1, 1, 1, 1]), "does not take weights"),
        (dict(c=[1, 1, 1, 1, 1]), "no unit failed"),
    ],
)
def test_rows_refused_by_name(change, match):
    DiscreteTimeRegression.fit_tvc(**GOOD, baseline="constant")
    with pytest.raises(ValueError, match=match):
        DiscreteTimeRegression.fit_tvc(**{**GOOD, **change})


def test_data_frame_columns_refused_by_name():
    df = pd.DataFrame(GOOD)
    with pytest.raises(ValueError, match="xr_col names the column 'stop'"):
        DiscreteTimeRegression.fit_tvc_from_df(df, "i", "xl", "stop", "c", "Z")
    with pytest.raises(ValueError, match="w_col"):
        DiscreteTimeRegression.fit_tvc_from_df(
            df, "i", "xl", "xr", "c", "Z", w_col="n"
        )


def test_an_aliased_column_is_left_out_with_one_warning():
    i, xl, xr, c, Z = ROWS
    both = np.column_stack([Z[:, 0], 2 * Z[:, 0] + 1, Z[:, 1]])
    with pytest.warns(UserWarning, match="cannot be estimated") as said:
        m = DiscreteTimeRegression.fit_tvc(i, xl, xr, c, both)
    assert len(said) == 1
    assert_array_equal(m.aliased, [1])
    want = DiscreteTimeRegression.fit_tvc(*ROWS)
    path = dict(xl=[0, 3])
    assert_allclose(
        m.sf_tvc([2, 6], [[0, 7, 0.5], [1, 7, 0.5]], **path),
        want.sf_tvc([2, 6], [[0, 0.5], [1, 0.5]], **path),
    )


# -- predictions along a path ------------------------------------------------


def test_sf_tvc_is_the_product_over_the_counts(model):
    k = np.arange(0, 12)
    ramp = CovariatePath.from_points(
        [0, 3, 3, 8], [[0, 0], [0, 1], [1, 1], [1, -1]]
    )
    steps = StepSchedule.from_changepoints([0, 3, 7], [[0, 1], [1, 0], [0, 2]])
    cycle = StepSchedule.cyclic([0, 2], [[0, 0.5], [1, 0.5]], period=5)
    on_cycle = [[float((j - 1) % 5 >= 2), 0.5] for j in range(1, 12)]
    on_steps = [[0, 1]] * 3 + [[1, 0]] * 4 + [[0, 2]] * 4
    # (a jump at 3 leaves count 3 the value before it)
    on_ramp = [
        [0, j / 3] if j <= 3 else [1, 1 - 2 * min((j - 3) / 5, 1)]
        for j in range(1, 12)
    ]
    for path, rows in ((ramp, on_ramp), (steps, on_steps), (cycle, on_cycle)):
        h = model.hf(k[1:], np.array(rows, dtype=float))
        want = np.r_[1.0, np.cumprod(1.0 - h)]
        assert_allclose(model.sf_tvc(k, path), want, rtol=1e-11)
        assert_allclose(
            model.Hf_tvc(k, path), -np.log(want), rtol=1e-9, atol=1e-13
        )
        # between counts the curve holds, and a query keeps its shape
        assert_allclose(model.sf_tvc(k + 0.9, path), want, rtol=1e-11)
        grid = model.sf_tvc(k.reshape(3, 4), path)
        assert_array_equal(grid, model.sf_tvc(k, path).reshape(3, 4))
        given = model.sf_tvc(k, path, given=4)
        assert_allclose(given[:5], 1.0)
        assert_allclose(given[4:], want[4:] / want[4], rtol=1e-10)
        assert_array_equal(given, model.sf_tvc(k, path, given=4.7))
    assert np.ndim(model.sf_tvc(3, steps)) == 0
    assert model.sf_tvc([], steps).shape == (0,)


def test_a_path_that_does_not_change_is_the_fixed_covariate(model):
    z = np.array([1.0, -0.4])
    x = np.array([-1, 0, 0.5, 1, 4, 9, 30, np.inf, np.nan])
    flat = StepSchedule.constant(z)
    assert_allclose(model.sf_tvc(x, flat), model.sf(x, z), rtol=1e-12)
    assert_allclose(
        model.Hf_tvc(x, [z, z], xl=[0, 3]), model.Hf(x, z), rtol=1e-12
    )
    assert np.isnan(model.sf_tvc(x, flat, given=np.nan)).all()
    assert_allclose(model.sf_tvc([2, 5], flat, given=np.inf), 1.0)


def test_paths_refused_by_name(model):
    with pytest.raises(ValueError, match="1 covariate.* fitted with 2"):
        model.sf_tvc(3, StepSchedule.constant([1.0]))
    with pytest.raises(ValueError, match="start at 2"):
        model.sf_tvc(3, StepSchedule.from_changepoints([2], [[0, 1]]))
    # given survival to 2, a path from 2 is enough
    late = StepSchedule.from_changepoints([2], [[0, 1]])
    assert_allclose(
        model.sf_tvc(5, late, given=2),
        model.sf(5, [0, 1]) / model.sf(2, [0, 1]),
    )
    with pytest.raises(ValueError, match="xl"):
        model.sf_tvc(3, [[0, 1], [1, 1]])
    if model.baseline != "free":
        wave = CovariatePath.from_callable(
            lambda t: np.column_stack([np.sin(t), t]), p=2
        )
        with pytest.raises(ValueError, match="infinite count"):
            model.sf_tvc(np.inf, wave)
    with pytest.raises(ValueError, match=r"cb\(k, z, on='hf'\)"):
        model.cb_tvc(3, late, given=2, on="hf")
    with pytest.raises(ValueError, match="on must be"):
        model.cb_tvc(3, late, given=2, on="qf")
    with pytest.raises(ValueError, match="method"):
        model.cb_tvc(3, late, given=2, method="exact")


# -- bounds along a path -----------------------------------------------------


@pytest.mark.parametrize("baseline", BASELINES)
@pytest.mark.parametrize("method", ["wald", "lr", "bootstrap", "bca"])
def test_bounds_on_a_path_that_does_not_change_are_cb(method, baseline):
    kw = dict(method=method)
    if method in ("bootstrap", "bca"):
        kw.update(n_boot=20, random_state=3)
    x, z = np.array([0, 1, 7]), np.array([1.0, 0.3])
    m = DiscreteTimeRegression.fit_tvc(*ROWS, baseline=baseline)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for on, bound in (
            ("sf", "two-sided"),
            ("ff", "lower"),
            ("Hf", "upper"),
        ):
            how = dict(on=on, bound=bound, **kw)
            got = m.cb_tvc(x, [z, z], xl=[0, 3], **how)
            assert_allclose(got, m.cb(x, z, **how), rtol=1e-8)


def test_wald_bounds_are_the_delta_method(model):
    """The gradient of log H along the path by central differences of the
    product of the hazards, at the public parameters."""
    k = 7
    rows = np.array([[0.0, 0.5]] * 3 + [[1.0, 0.5]] * 4)
    inverse = {
        "cloglog": lambda e: -np.expm1(-np.exp(e)),
        "logit": lambda e: 1 / (1 + np.exp(-e)),
        "probit": lambda e: __import__("scipy.stats").stats.norm.cdf(e),
    }[model.link]
    counts = np.arange(1.0, k + 1)
    if model.baseline == "free":
        B = np.array(
            [
                [f"alpha_{int(j)}" == p for p in model.parameter_names[:-2]]
                for j in counts
            ],
            dtype=float,
        )
    elif model.baseline == "constant":
        B = np.ones((k, 1))
    else:
        B = np.column_stack([np.ones(k), np.log(counts)])
    use = B.any(axis=1)  # (a count with no failure has hazard 0)
    X = np.column_stack([B, rows])[use]

    def log_H(b):
        return np.log(-np.sum(np.log1p(-inverse(X @ b))))

    b, step = model.params, 1e-5
    E = np.eye(b.size) * step
    g = np.array([(log_H(b + e) - log_H(b - e)) / (2 * step) for e in E])
    se = np.sqrt(g @ model.covariance() @ g)
    want = np.exp(log_H(b) + np.array([-1, 1]) * 1.959963984540054 * se)
    path = dict(Z=[[0, 0.5], [1, 0.5]], xl=[0, 3])
    assert_allclose(model.cb_tvc(k, on="Hf", **path), want, rtol=1e-7)
    assert_allclose(model.cb_tvc(k, **path), np.exp(-want[::-1]), rtol=1e-7)


@pytest.mark.parametrize("given", [None, 2])
def test_likelihood_ratio_bounds_against_a_search_on_a_line(given):
    """A constant baseline and one covariate: with H along the path held
    at ``t``, the intercept is found for each coefficient by a root, and
    the likelihood maximised over the coefficient alone. The deviance at
    each bound is the critical value."""
    from scipy.optimize import brentq, minimize_scalar

    i, xl, xr, c, Z = ROWS
    m = DiscreteTimeRegression.fit_tvc(
        i, xl, xr, c, Z[:, 0], baseline="constant"
    )
    k, y, z = _person_periods(i, xl, xr, c, Z[:, :1])
    z = z[:, 0]
    path = StepSchedule.from_changepoints([0, 3], [0, 1])
    off, on = 3 - (given or 0), 5

    def ll(a, b):
        H = np.exp(a + b * z)
        return np.sum(np.where(y == 1, np.log(-np.expm1(-H)), -H))

    def held(H):
        # (cloglog: a count's cumulative hazard is exp(a + b z))
        def at(b):
            return brentq(
                lambda a: np.exp(a) * (off + on * np.exp(b)) - H,
                -40,
                20,
                xtol=1e-14,
            )

        out = minimize_scalar(
            lambda b: -ll(at(b), b),
            bounds=(-4, 6),
            method="bounded",
            options={"xatol": 1e-9},
        )
        return -out.fun

    assert_allclose(
        m.Hf_tvc(8, path, given=given),
        np.exp(m.params[0]) * (off + on * np.exp(m.params[1])),
    )
    ends = m.cb_tvc(8, path, given=given, on="Hf", method="lr")
    for H in ends:
        assert_allclose(
            2 * (m.log_likelihood - held(H)), 3.841458820694124, rtol=1e-6
        )
    assert ends[0] < m.Hf_tvc(8, path, given=given) < ends[1]


def test_likelihood_ratio_bound_with_the_hazard_in_the_middle():
    """A pulse of a covariate on counts 4 and 5: the count that carries
    the hazard is neither the first nor the last. The upper bound holds
    its deviance, and no point of a random search of the region has a
    greater H."""
    m = DiscreteTimeRegression.fit_tvc(*ROWS, baseline="log")
    pulse = StepSchedule.from_changepoints([0, 3, 5], [[0, 0], [4, 0], [0, 0]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        hi = m.cb_tvc(9, pulse, on="Hf", method="lr", bound="upper")
    k, y, z = _person_periods(*ROWS)
    X = np.column_stack([np.ones(k.size), np.log(k), z])
    j = np.arange(1.0, 10.0)
    P = np.column_stack(
        [np.ones(9), np.log(j), 4.0 * ((j > 3) & (j <= 5)), np.zeros(9)]
    )
    rng = np.random.default_rng(8)
    L = np.linalg.cholesky(m.covariance())
    crit = 2.705543454095404  # one-sided 5%
    best = 0.0
    for _ in range(4000):
        d = L @ (lambda v: v / np.linalg.norm(v))(rng.normal(size=4))
        for t in (1.3, 1.5, 1.6, 1.7, 1.8, 2.0):
            b = m.params + t * d
            H = np.exp(X @ b)
            ll = np.sum(np.where(y == 1, np.log(-np.expm1(-H)), -H))
            if 2 * (m.log_likelihood - ll) <= crit:
                best = max(best, float(np.exp(P @ b).sum()))
    assert 0.8 * hi < best <= hi * (1 + 1e-9)


@pytest.mark.parametrize("baseline", BASELINES)
def test_bootstrap_bounds_are_of_refits_to_resampled_units(baseline):
    """The percentiles of the public fitter's curves on the same
    resamples, made here: each unit drawn with every row it has."""
    i, xl, xr, c, Z = ROWS
    m = DiscreteTimeRegression.fit_tvc(*ROWS, baseline=baseline)
    path = dict(Z=[[0, 0.5], [1, 0.5]], xl=[0, 3])
    x = np.array([3.0, 6.0])
    rng = np.random.default_rng(5)
    values, coefs = [], []
    for _ in range(100):
        times = rng.multinomial(60, np.full(60, 1 / 60))
        refit = DiscreteTimeRegression.fit_tvc(
            *ROWS, n=times[i], baseline=baseline
        )
        values.append(np.log(refit.Hf_tvc(x, **path)))
        coefs.append(refit.beta[0])
    kw = dict(method="bootstrap", n_boot=100, random_state=5)
    want = np.exp(np.quantile(values, [0.025, 0.975], axis=0).T)
    assert_allclose(m.cb_tvc(x, on="Hf", **path, **kw), want, rtol=1e-9)
    assert_allclose(
        m.param_cb("coef_0", **kw),
        np.quantile(coefs, [0.025, 0.975]),
        rtol=1e-9,
    )


# -- the rest of the model ---------------------------------------------------


def test_summary_draws_and_criteria_work(model):
    table = model.summary()
    assert_allclose(table["estimate"], model.params)
    draws, _ = model.random(20, [[0, 0]], random_state=0)
    assert draws.shape == (20,)
    assert model.maximum == "verified"
    trials = _person_periods(*ROWS)[0].size
    assert_allclose(
        model.bic(), model.params.size * np.log(trials) + 2 * model.neg_ll()
    )
    assert "Units      : 60 (" in repr(model)


@pytest.mark.parametrize("ids", ["numbers", "text", "tuples"])
def test_saving_and_pickling(ids):
    i, xl, xr, c, Z = ROWS
    units = {
        "numbers": i,
        "text": [f"u{u}" for u in i],
        "tuples": [("line", int(u)) for u in i],
    }[ids]
    m = DiscreteTimeRegression.fit_tvc(units, xl, xr, c, Z, baseline="log")
    d = json.loads(json.dumps(m.to_dict(), allow_nan=False))
    assert d["schema"] == 8
    plain = DiscreteTimeRegression.fit([1, 2, 2, 3], c=[0, 0, 1, 0])
    assert "tvc_subject_ids" not in plain.to_dict()
    assert plain.to_dict()["schema"] == 1
    path = dict(Z=[[0, 0.5], [1, 0.5]], xl=[0, 3])
    kw = dict(method="bootstrap", n_boot=20, random_state=2)
    for back in (sp.from_dict(d), pickle.loads(pickle.dumps(m))):
        assert back.is_tvc
        assert list(back.tvc_subject_ids) == list(m.tvc_subject_ids)
        assert_array_equal(back.params, m.params)
        assert_array_equal(
            back.sf_tvc([2, 6], **path), m.sf_tvc([2, 6], **path)
        )
        assert_array_equal(
            back.cb_tvc(6, **path, **kw), m.cb_tvc(6, **path, **kw)
        )


# -- a known truth -----------------------------------------------------------


def _simulate(rng, n, alpha, gamma, beta):
    """Units whose first covariate switches on after a count from 1 to 8,
    watched for 12 counts, one row a unit and count at risk (in the
    fit's rows, one row each)."""
    switch = rng.integers(1, 9, n)
    load = rng.integers(0, 2, n).astype(float)
    k = np.arange(1, 13)
    on = (k[None, :] > switch[:, None]).astype(float)
    eta = alpha + gamma * np.log(k) + beta[0] * on + beta[1] * load[:, None]
    failed = rng.uniform(size=(n, 12)) < -np.expm1(-np.exp(eta))
    first = np.where(failed.any(axis=1), failed.argmax(axis=1), 11)
    u, j = np.nonzero(k[None, :] - 1 <= first[:, None])
    Z = np.column_stack([on[u, j], load[u]])
    return u, j.astype(float), j + 1.0, 1 - failed[u, j].astype(int), Z


def test_it_recovers_a_known_truth():
    truth = np.array([-3.0, 0.4, 0.8, -0.5])
    rows = _simulate(
        np.random.default_rng(20261223), 4000, -3.0, 0.4, (0.8, -0.5)
    )
    m = DiscreteTimeRegression.fit_tvc(*rows, baseline="log")
    z = (m.params - truth) / m.standard_errors()
    assert np.all(np.abs(z) < 3.5), z
    k = np.arange(1, 13)
    on = (k > 4).astype(float)
    want = np.exp(-np.cumsum(np.exp(-3.0 + 0.4 * np.log(k) + 0.8 * on)))
    got = m.sf_tvc(k, [[0, 0], [1, 0]], xl=[0, 4])
    assert np.max(np.abs(got - want)) < 0.03


def test_the_bounds_cover_a_known_truth():
    """200 samples of 120 units: the 95% bounds on the changing
    covariate's coefficient and on the survival along a path hold the
    truth in 90% to 99% of them."""
    rng = np.random.default_rng(7)
    k = np.arange(1, 9)
    on = (k > 4).astype(float)
    sf = np.exp(-np.sum(np.exp(-3.0 + 0.4 * np.log(k) + 0.8 * on)))
    hits = {}
    for _ in range(200):
        rows = _simulate(rng, 120, -3.0, 0.4, (0.8, -0.5))
        m = DiscreteTimeRegression.fit_tvc(*rows, baseline="log")
        for method in ("wald", "lr"):
            lo, hi = m.param_cb("coef_0", method=method)
            hits.setdefault(method + " beta", []).append(lo <= 0.8 <= hi)
            lo, hi = m.cb_tvc(8, [[0, 0], [1, 0]], xl=[0, 4], method=method)
            hits.setdefault(method + " sf", []).append(lo <= sf <= hi)
    rates = {name: float(np.mean(v)) for name, v in hits.items()}
    assert all(0.90 <= r <= 0.99 for r in rates.values()), rates
