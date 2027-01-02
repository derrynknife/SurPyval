"""Start-stop rows (each entering where the one before ended still running)
are fitted as the untruncated data they are."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.diagnostics.univariate import transform
from surpyval.univariate.parametric._start_stop import joined_rows
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

#: Eight units, as they are, and in rows: the unit found failed by 9 and the
#: one that failed between 13 and 15 entered after 0 in their last row
UNITS = dict(
    x=[[8, 8], [12, 12], [7, 7], [13, 15], [3, 9], [11, 11], [6, 6], [20, 20]],
    c=[0, 0, 0, 2, 2, 0, 1, 1],
)
ROWS = dict(
    x=[
        *([5, 5], [8, 8]),
        *([5, 5], [9, 9], [12, 12]),
        [7, 7],
        *([5, 5], [13, 15]),
        *([3, 3], [9, 9]),
        [11, 11],
        [6, 6],
        *([10, 10], [20, 20]),
    ],
    c=[1, 0, 1, 1, 0, 0, 1, 2, 1, -1, 0, 1, 1, 1],
    tl=[0, 5, 0, 5, 9, 0, 0, 5, 0, 3, 0, 0, 0, 10],
)
FAMILIES = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Gamma",
    "Gompertz",
    "BirnbaumSaunders",
    "InverseGaussian",
    "Exponential",
    "DiscreteWeibull",
]


@pytest.mark.parametrize("name", FAMILIES)
def test_start_stop_rows_are_fitted_as_the_units_they_are(name):
    dist = getattr(sp, name)
    whole, rows = dist.fit(**UNITS), dist.fit(**ROWS)
    assert rows.maximum == whole.maximum
    assert rows.maximum_gap == whole.maximum_gap
    np.testing.assert_allclose(rows.params, whole.params, rtol=1e-12)
    np.testing.assert_allclose(rows.neg_ll(), whole.neg_ll(), rtol=1e-12)
    # the likelihood of the rows as given is the same, anywhere
    given, away = sp.SurpyvalData(**ROWS), 1.1 * np.asarray(rows.params)
    away = np.minimum(away, 0.95) if name == "DiscreteWeibull" else away
    np.testing.assert_allclose(
        dist._neg_ll_func(given, *away, 0.0, 0.0, 1.0),
        dist._neg_ll_func(sp.SurpyvalData(**UNITS), *away, 0.0, 0.0, 1.0),
        rtol=1e-12,
    )
    # and the model keeps them
    assert rows.surv_data.equals(given)
    assert rows.data["n"].sum() == len(ROWS["c"])
    np.testing.assert_array_equal(rows.data["t"], given.t)


def test_a_model_of_start_stop_rows_keeps_them():
    model = sp.LogNormal.fit(**ROWS)
    assert model.maximum == "verified"
    back = type(model).from_dict(model.to_dict(with_data=True))
    assert back.maximum == "verified"
    np.testing.assert_array_equal(back.data["t"], model.data["t"])
    np.testing.assert_array_equal(back.data["n"], model.data["n"])
    # and a bootstrap draws from them
    assert model.bootstrap(3, random_state=1).params.shape == (3, 2)


def test_data_without_a_maximum_are_refused_in_rows_too():
    # one failure time explains every unit
    with pytest.raises(NoFiniteMaximumError, match="single failure time"):
        sp.Weibull.fit(x=[5, 9, 9, 7], c=[1, 0, 0, 1], tl=[0, 5, 0, 0])


def test_only_units_alike_cancel():
    """A row for a row, by the counts, and only at the same age, but for the
    last digits of it."""
    n = [5, 2, 1, 1, 3]
    x, c, tl = [5, 8, 12, 5, 7], [1, 0, 0, 1, 0], [0, 5, 5, 0, 0]
    data = sp.SurpyvalData(x=x, c=c, n=n, tl=tl)
    joined = joined_rows(sp.Weibull, data)
    # (six were running at 5, and three entered there)
    np.testing.assert_array_equal(joined.x, [5, 7, 8, 12])
    np.testing.assert_array_equal(joined.c, [1, 0, 0, 0])
    np.testing.assert_array_equal(joined.n, [3, 3, 2, 1])
    assert not np.isfinite(joined.t).any()

    def left_alone(dist=sp.Weibull, offset=False, **changed):
        given = {**dict(x=x, c=c, n=n, tl=tl), **changed}
        return joined_rows(dist, sp.SurpyvalData(**given), offset) is None

    assert not left_alone(tl=[0, 5, np.nextafter(5, 6), 0, 0])
    assert not left_alone(tl=[0, np.nextafter(5, 0), np.nextafter(5, 6), 0, 0])
    assert left_alone(tl=[0, 5, 5 + 1e-13, 0, 0])
    assert left_alone(n=[1, 2, 1, 1, 3])
    assert left_alone(tr=[np.inf] * 4 + [30])
    assert left_alone(w=[1, 2, 1, 1, 1])
    assert left_alone(tl=None)
    # an age of 0 is a late entry where there are ages before it
    assert left_alone(dist=sp.Normal) and left_alone(offset=True)
    start = [-np.inf, 5, 5, -np.inf, -np.inf]
    assert not left_alone(dist=sp.Normal, tl=start)
    assert not left_alone(offset=True, tl=start)


@pytest.mark.parametrize(
    "options",
    [{"offset": True}, {"lfp": True}, {"zi": True}, {"fixed": {"beta": 2.0}}],
    ids=lambda options: next(iter(options)),
)
@fit_anyway()
def test_with_an_option_too(options):
    start = -np.inf if "offset" in options else 0.0
    x = [5, 6, 8, 9, 11, 14, 30, 30, 5, 7]
    c = [0, 0, 0, 0, 0, 0, 1, 1, 0, 0]
    first = np.array([0, 0, 3, 4, 0, 6, 10, 0, 0, 2])
    late = first > 0
    rows = dict(
        x=[*x, *first[late]],
        c=[*c, *np.ones(late.sum(), int)],
        tl=[*np.where(late, first, start), *np.full(late.sum(), start)],
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        whole = sp.Weibull.fit(x, c=c, **options)
        model = sp.Weibull.fit(**rows, **options)
    assert model.maximum == whole.maximum
    np.testing.assert_allclose(model.params, whole.params, rtol=1e-12)
    np.testing.assert_allclose(model.neg_ll(), whole.neg_ll(), rtol=1e-12)


def fitted_both_ways():
    """Forty lives, a quarter cut off, in a row each, and with 23 of them in
    two."""
    rng = np.random.default_rng(8)
    life = np.round(100 * rng.weibull(2, 40), 1) + 0.1
    c = (rng.random(40) < 0.25).astype(int)
    cut = np.round(life * rng.random(40) * 0.9, 1)
    two = (rng.random(40) < 0.6) & (cut > 0)
    whole = sp.LogNormal.fit(life, c=c)
    rows = sp.LogNormal.fit(
        np.r_[life, cut[two]],
        c=np.r_[c, np.ones(two.sum(), dtype=int)],
        tl=np.r_[np.where(two, cut, 0), np.zeros(two.sum())],
    )
    assert two.sum() == 23
    return whole, rows


def test_criteria_and_bounds_are_those_of_the_units():
    # (the criteria count the failures, as many in rows)
    whole, rows = fitted_both_ways()
    for name in ("aic", "aic_c", "bic"):
        a, b = getattr(whole, name)(), getattr(rows, name)()
        np.testing.assert_allclose(b, a, rtol=1e-12)
    for method in ("lr", "wald"):
        a, b = (m.cb([50.0], on="sf", method=method) for m in (whole, rows))
        np.testing.assert_allclose(b, a, rtol=1e-6)


@pytest.mark.parametrize(
    "heuristic", ["Nelson-Aalen", "Kaplan-Meier", "Fleming-Harrington"]
)
def test_the_probability_plot_has_the_same_failures(heuristic):
    whole, rows = (
        m.get_plot_data(heuristic=heuristic) for m in fitted_both_ways()
    )
    for name in ("x_", "F"):
        np.testing.assert_allclose(
            np.asarray(rows[name])[np.asarray(rows["failed"])],
            np.asarray(whole[name])[np.asarray(whole["failed"])],
            rtol=1e-12,
        )
    # with a mark for each row that ended still running
    assert len(rows["x_censored"]) == len(whole["x_censored"]) + 23


def test_the_residuals_of_a_units_rows_add_up_to_its_own():
    """The goodness-of-fit tests take the rows, each from its entry."""
    totals = []
    for model in fitted_both_ways():
        d = model.data
        seen = -np.log1p(-transform(model, d["x"], d["t"]))
        totals.append(np.sum(d["n"] * seen))
    np.testing.assert_allclose(totals[1], totals[0], rtol=1e-12)


def test_a_start_that_differs_from_its_stop_in_the_last_digit():
    # 0.1 * 3 is one unit in the last place above 0.3
    assert 0.1 * 3 != 0.3
    typed = sp.LogNormal.fit(
        [0.3, 0.8, 0.5, 0.9], c=[1, 0, 0, 0], tl=[0, 0.3, 0, 0]
    )
    worked = sp.LogNormal.fit(
        [0.3, 0.8, 0.5, 0.9], c=[1, 0, 0, 0], tl=[0, 0.1 * 3, 0, 0]
    )
    assert typed.maximum == worked.maximum == "verified"
    np.testing.assert_allclose(worked.params, typed.params, rtol=1e-9)
    # these data were refused, where the start at 2 was the next number up
    rows = dict(
        x=[2, 5, 7, 8, 3, 4, 5, 5, 9, 10],
        c=[1, 0, 1, 1, 1, 1, 1, 1, 1, 1],
        n=[2, 2, 1, 1, 2, 2, 2, 1, 1, 1],
    )
    tl = np.array([0.0, 2, 0, 7, 0, 3, 4, 0, 5, 9])
    first = sp.BirnbaumSaunders.fit(**rows, tl=tl)
    tl[1] = np.nextafter(2, 3)
    model = sp.BirnbaumSaunders.fit(**rows, tl=tl)
    assert first.maximum == model.maximum == "verified"
    np.testing.assert_allclose(model.params, [0.52023, 8.82652], rtol=1e-5)


def test_rows_of_no_length_alone_are_left():
    data = sp.SurpyvalData(x=[5.0], c=[1], tl=[np.nextafter(5, 0)])
    assert joined_rows(sp.Weibull, data) is None
