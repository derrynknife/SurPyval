"""Additive hazards fits with late entry on a Weibull or a Gompertz baseline:
the higher peak at another shape, whether there is a best answer, and whether
the fit is it (``docs/proofs/additive_weibull.rst``, theorems 11 to 17)."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton
from surpyval.univariate.regression.additive_hazards import (
    _other_shapes,
    _peak,
    _shape_ceiling,
)
from surpyval.utils.no_maximum import estimates_only

PAGE = "proofs/additive_weibull"


def _data(seed):
    """Random units, some or all of them watched from later than 0."""
    rng = np.random.default_rng([102, seed])
    p, n = 1 + seed % 2, int(rng.integers(12, 80))
    Z = (
        rng.normal(size=(n, p))
        if seed % 4 < 2
        else rng.integers(0, 2, (n, p)).astype(float)
    )
    x = 5 * rng.weibull(rng.uniform(0.6, 4), n)
    rate = 0.01 + 0.1 * np.abs(Z).sum(1)
    x = np.minimum(x, rng.exponential(size=n) / rate) + 0.02
    e = x * rng.uniform(0, 0.95, n)
    if seed % 3 == 0:
        e = e * (rng.random(n) < 0.5)
    cut = np.quantile(x, rng.uniform(0.6, 1))
    c, x = (x > cut).astype(int), np.minimum(x, cut)
    ok = e < x
    return x[ok], Z[ok], c[ok], np.where(e[ok] > 0, e[ok], -np.inf)


def _fit(x, Z, c, tl, law=sp.Weibull, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.AH(law).fit(x, Z, c=c, tl=tl, **kwargs)


# The log-likelihood and the shape of the best, where the first search's answer
# is lower (#2369)
LOWER = {
    22: (-14.93634, 1.0763),
    47: (-83.78494, 2.0032),
    49: (-6.80278, 1.0000),
    143: (-8.75123, 0.0884),
}


@pytest.mark.parametrize("seed", LOWER)
@pytest.mark.parametrize("w", [None, 2.5])
def test_the_search_goes_on_to_the_higher_peak(seed, w, monkeypatch):
    x, Z, c, tl = _data(seed)
    w = None if w is None else np.full(x.size, w)
    best, shape = LOWER[seed]
    model = _fit(x, Z, c, tl, w=w)
    each = 1.0 if w is None else w[0]
    assert -model.neg_ll() == pytest.approx(best * each, abs=1e-4 * each)
    assert model.params[1] == pytest.approx(shape, rel=1e-3)
    # It is the best there is
    found = model.maximum_check()
    assert found.status == "proven" and found.maximum_exists is True
    assert found.theorem == f"{PAGE}: Theorem 17"
    assert found.gap <= 1e-6 * each
    # A bootstrap's refits are at the same peak
    with estimates_only():
        again = _fit(x, Z, c, tl, w=w)
    np.testing.assert_allclose(again.params, model.params, rtol=1e-9)
    if seed == 49:
        # (where the first search ends hangs on a start that runs off: below)
        return
    # Without the look at the other shapes the search ends lower (where, can
    # hang on the machine)
    monkeypatch.setattr(_other_shapes, "rows_from", lambda *args: None)
    before = _fit(x, Z, c, tl, w=w)
    assert -before.neg_ll() < (best - 0.01) * each
    found = before.maximum_check()
    assert found.status == "beaten"
    there = each * before.model.neg_ll(before.data, *found.params)
    rise = before.neg_ll() - there
    assert found.by == pytest.approx(rise, abs=1e-6 * each) and rise > 0


@pytest.mark.parametrize("law", [sp.Weibull, sp.Gompertz])
def test_other_fits_stay_where_they_are(law, monkeypatch):
    fits = {s: _fit(*_data(s), law=law) for s in range(12)}
    monkeypatch.setattr(_other_shapes, "rows_from", lambda *args: None)
    for seed, model in fits.items():
        before = _fit(*_data(seed), law=law)
        np.testing.assert_array_equal(model.params, before.params)
        assert model.maximum == before.maximum


@pytest.mark.parametrize("law", [sp.Weibull, sp.Gompertz])
def test_the_curve_over_the_shapes_is_the_models(law):
    tried = 0
    for seed in range(6):
        x, Z, c, tl = _data(seed)
        model = _fit(x, Z, c, tl, law=law)
        rows = _shape_ceiling.rows_of(model)
        weibull = law is sp.Weibull
        for s in (0.4, 1.0, 2.5) if weibull else (-3.0, 0.0, 0.5, 4.0):
            level, params = _other_shapes.value(rows, s)
            if params is None or not np.isfinite(level):
                continue
            own = params[0] * x.max() if not weibull else params[1]
            if s:
                assert own == pytest.approx(s)
                there = -model.model.neg_ll(model.data, *params)
                assert there == pytest.approx(level, abs=1e-6)
            tried += 1
    assert tried >= 15


def test_whether_there_is_a_best_answer():
    # Failures at 2 and 5 among units with covariates of 0, one last seen at 9
    x, Z = np.array([2.0, 5, 9, 4, 6]), np.array([[0.0], [0], [0], [1], [1]])
    c = [0, 0, 1, 0, 0]
    one, all_ = [0, 1, 0, 0, 2], [1, 2, 4, 1, 3]
    for law in (sp.Weibull, sp.Gompertz):
        found = _fit(x, Z, c, one, law=law).maximum_check()
        assert found.maximum_exists is True
    model = _fit(x, Z, c, all_, law=sp.Gompertz)
    assert model.maximum_exists is True
    # Without one seen as late as the last failure nothing is known
    model = _fit(x[[0, 1, 3, 4]], Z[[0, 1, 3, 4]], None, [0, 1, 0, 2])
    assert model.maximum_exists is None


def test_a_weibull_that_only_a_limit_is_the_best_of():
    # The page's example: the likelihood rises all the way as the shape falls
    # to 0, unless one of the units was watched from 0
    x, c = [1, 1, 10, 10], [0, 0, 1, 1]
    Z = np.array([[0.0], [0], [1], [-1]])
    with pytest.raises(ValueError, match="only in the limit of a shape of 0"):
        _fit(x, Z, c, [0.5, 0.5, 1, 1])
    model = _fit(x, Z, c, [0.5, 0.5, 1, 1], init=[5.0, 0.5, 0.0])
    assert model.maximum_exists is None
    found = model.maximum_check()
    assert found.maximum_exists is None and found.status != "beaten"
    assert _fit(x, Z, c, [0.5, 0.5, 1, 0]).maximum_exists is True
    # With an entry at 0.01 for 1/2 some members are above the limit
    model = _fit(x, Z, c, [0.01, 0.01, 1, 1])
    assert model.maximum_exists is True


def test_the_ceiling_of_the_limit():
    # l0 = 2 log v - v D(0), at its highest at v = 2 / D(0)
    x, e = np.array([1.0, 1, 10, 10]), np.array([0.5, 0.5, 1, 1])
    rows = _shape_ceiling.Rows(
        x,
        np.array([True, True, False, False]),
        np.ones(4),
        np.array([[0.0], [0], [1], [-1]]),
        e=e,
    )
    D = 2 * np.log(2) + 2 * np.log(10)
    limit = 2 * np.log(2 / D) - 2
    found = _shape_ceiling.ceiling_at_0(rows)
    assert limit <= found <= limit + 1e-5


def test_a_users_own_class_is_not_told_what_is_proven_of_ours():
    # The warning of a fit whose baseline gathers at the last failure
    ours = type(sp.WeibullAH)
    own = type("Own", (ours,), {"__module__": "mine"})
    x, Z = [4, 5, 6, 9], [[1.0], [1], [1], [0]]
    said = []
    for fitter in (sp.WeibullAH, own("Own", sp.Weibull)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            fitter.fit(x, Z)
        said.append(" ".join(str(w.message) for w in caught))
    assert "no highest point" in said[0]
    assert "no highest point" not in said[1]


@pytest.mark.parametrize("some", [True, False])
@pytest.mark.parametrize("growth", [-0.7, -0.1, 0.0, 0.4])
def test_better_parameters_are_those_of_the_package(growth, some):
    # (a falling hazard's scale is counted from the first entry in the
    # ceiling, and from 0 in the package)
    rng = np.random.default_rng([48, 2])
    Z = np.tile([0.0, 1.0], 25)[:, None]
    x = np.minimum(
        rng.exponential(size=50),
        rng.exponential(size=50) / (1e-9 + 0.1 * Z[:, 0]),
    )
    x = x + 0.1
    cut = np.quantile(x, 0.8)
    c, x = (x > cut).astype(int), np.minimum(x, cut)
    entry = x * rng.uniform(0.05, 0.6, 50)
    if some:
        entry[::3] = 0
    model = _fit(x, Z, c, entry, law=sp.Gompertz)
    rows = _shape_ceiling.rows_of(model)
    level, params = _other_shapes.value(rows, growth * x.max())
    assert params[0] == pytest.approx(growth)
    there = -float(model.model.neg_ll(model.data, *params))
    assert there == pytest.approx(level, abs=1e-6)
    # And what maximum_check() gives a fit below the best
    worse = SimpleNamespace(
        model=model.model,
        data=model.data,
        _neg_ll=model._neg_ll + 1e3,
        params=model.params,
    )
    better = _peak._better(worse, rows, growth)
    there = -float(model.model.neg_ll(model.data, *better.params))
    assert there + worse._neg_ll == pytest.approx(better.by, abs=1e-5)
    assert better.by == pytest.approx(1e3, abs=1e-4)


def test_a_higher_peak_on_the_boundary_of_the_support():
    # A falling hazard at first; the higher one rises, with a cumulative
    # hazard of 0 at the entry of a unit
    x, Z, c, tl = _data(199)
    model = _fit(x, Z, c, tl, law=sp.Gompertz)
    assert model.params[0] > 4 and model.held_at is not None
    assert -model.neg_ll() == pytest.approx(-9.20779, abs=1e-4)
    # Nothing that the model allows near it is higher
    rng, tried = np.random.default_rng(5), 0
    for _ in range(4000):
        size = 10 ** rng.uniform(-6, -1)
        a, b, *beta = model.params * (1 + size * rng.normal(size=4))
        more, e = Z @ beta, np.maximum(tl, 0)
        h = b * np.exp(a * x) + more
        at_x = b * np.expm1(a * x) / a + x * more
        at_e = b * np.expm1(a * e) / a + e * more
        if min(h.min(), at_x.min(), at_e.min()) < 0:
            continue
        tried += 1
        level = np.sum(np.log(h[c == 0])) - np.sum(at_x - at_e)
        assert level <= -model.neg_ll() + 1e-8
    assert tried > 1000


def test_an_end_that_is_no_peak_is_not_taken(monkeypatch):
    x, Z, c, tl = _data(47)
    monkeypatch.setattr(_other_shapes, "is_peak", lambda *args: False)
    with pytest.warns(UserWarning, match="higher by about 0.01"):
        model = sp.WeibullAH.fit(x, Z, c=c, tl=tl)
    assert model.maximum == "local maximum"
    assert -model.neg_ll() < LOWER[47][0] - 0.01
    assert model.maximum_exists is True
    assert model.maximum_check().status == "beaten"


def test_what_is_a_peak():
    x, Z, c, tl = _data(47)
    model = _fit(x, Z, c, tl)
    rows = _shape_ceiling.rows_of(model)
    level, there = -model.neg_ll(), np.array(model.params)
    assert _other_shapes.is_peak(rows, there, level)
    for shape in (1.9, 2.1):
        level, there = _other_shapes.value(rows, shape)
        assert not _other_shapes.is_peak(rows, there, level)


@pytest.mark.parametrize("law", [sp.Weibull, sp.Gompertz])
def test_the_work_of_a_check_is_bounded(law, monkeypatch):
    # One failure among many running: no number of ranges tried so far has
    # settled these (20,000 took minutes)
    x = [5.913, 6.771, 6.163, 8.268, 4.644, 4.59, 6.019]
    e = [4.0108, 5.8265, 1.7768, 7.2329, 2.5362, 3.0399, 3.0252]
    Z = np.array([0.25, 1.01, 1.07, 0.27, -0.05, 0.93, 0.41])[:, None]
    monkeypatch.setattr(_shape_ceiling, "RANGES", 600)
    model = _fit(x, Z, [1] * 6 + [0], e, law=law)
    found = _shape_ceiling.check_shapes(model)
    assert found.gap is None and found.ranges < _shape_ceiling.RANGES + 65
    answer = model.maximum_check()
    assert answer.status in ("not known", "exists")
    assert "the work ran out" in answer.why


def test_many_units_are_given_fewer_ranges():
    def most(n):
        ones = np.ones(n)
        return _shape_ceiling._most(
            _shape_ceiling.Rows(ones, ones > 0, ones, ones[:, None])
        )

    assert _shape_ceiling.RANGES > most(10) > most(1000) >= most(10_000) > 150


def test_a_start_that_ran_off_does_not_refuse_data_with_a_best_answer(
    monkeypatch,
):
    # (the Weibull's own fit to the ages can end at a scale of 0, and does on
    # some versions of the search)
    x, Z, c, tl = _data(49)
    ran_off = SimpleNamespace(params=np.array([0.0, 0.009]))
    monkeypatch.setattr(_fit_skeleton, "baseline_start", lambda *args: ran_off)
    model = _fit(x, Z, c, tl)
    assert -model.neg_ll() == pytest.approx(LOWER[49][0], abs=1e-4)
    assert model.maximum_check().status == "proven"


@pytest.mark.parametrize(
    "given",
    [
        {"init": [0.0, 1.0, 0.0, 0.0]},
        {"fixed": {"beta": 1.5}},
        {"fixed": {"alpha": 2.0}},
        {"fixed": {"coef_0": -0.15}},
        {"xl": "ends"},
    ],
    ids=["init", "shape", "scale", "coefficient", "interval"],
)
def test_other_calls_keep_the_refusal_of_their_start(given, monkeypatch):
    x, Z, c, tl = _data(49)
    ran_off = SimpleNamespace(params=np.array([0.0, 0.0]))
    monkeypatch.setattr(_fit_skeleton, "baseline_start", lambda *args: ran_off)
    if "xl" in given:
        # (one row known only to have failed after an age, by none)
        x = np.column_stack([x, x])
        x[0, 1], c = np.inf, None
        given = {}
    with pytest.raises(ValueError) as told:
        _fit(x, Z, c, tl, **given)
    assert "not finite at the initial" in str(told.value)
    assert "limit of a shape" not in str(told.value)


@pytest.mark.parametrize("held", [None, 0.0], ids=["twice", "held at 0"])
@pytest.mark.parametrize("center", [False, True])
def test_a_covariate_that_is_not_searched_does_not_hide_the_peak(held, center):
    x, Z, c, tl = _data(47)
    if held is None:
        more, fixed = Z[:, 0], None
    else:
        more, fixed = np.cos(np.arange(x.size)), {"coef_2": held}
    alone = _fit(x, Z, c, tl, center=center)
    both = np.c_[Z, more]
    model = _fit(x, both, c, tl, fixed=fixed, center=center)
    assert model.neg_ll() == pytest.approx(alone.neg_ll(), abs=1e-6)
    np.testing.assert_allclose(model.params[:4], alone.params, rtol=1e-3)
    assert np.isnan(model.params[4]) if held is None else not model.params[4]


def test_many_units_are_looked_at_only_where_the_search_left_a_doubt(
    monkeypatch,
):
    x, Z, c, tl = _data(47)
    monkeypatch.setattr(_other_shapes, "MOST_UNITS", x.size - 1)
    assert -_fit(x, Z, c, tl).neg_ll() < LOWER[47][0] - 0.01
    monkeypatch.setattr(_other_shapes, "MOST_UNITS", x.size)
    assert -_fit(x, Z, c, tl).neg_ll() > LOWER[47][0] - 1e-4
