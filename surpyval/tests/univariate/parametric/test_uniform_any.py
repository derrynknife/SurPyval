"""A Uniform fitted by maximum likelihood to censored and truncated rows is
solved for (#2524): against the likelihood from its definition, on a grid and
from many random places, on every kind of row in every kind of window."""

import json
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError

INF = np.inf


def _length(low, high, a, b):
    return np.minimum(high, b) - np.maximum(low, a)


def _log_likelihood(rows, a, b):
    """From the definition: the chance of each row's range, given its window,
    for laws on ``[a, b]`` (arrays)."""
    a, b = np.atleast_1d(a)[:, None], np.atleast_1d(b)[:, None]
    start, end, tl, tr, n = rows
    exact = start == end
    held = (a <= start) & (start <= b)
    with np.errstate(all="ignore"):
        inside = np.where(exact, 1.0 * held, _length(start, end, a, b))
        window = _length(tl, tr, a, b)
        good = np.all((inside > 0) & (window > 0), axis=1)
        out = np.sum(n * np.log(inside / window), axis=1)
    return np.where(good, out, -INF)


def _sample(rng, units=1.0):
    """Rows of every kind in windows of every kind, some with an end at that
    of another row: ``fit``'s arguments, and the rows of the definition."""
    size = int(rng.integers(3, 14))
    x = np.round(rng.uniform(1, 9, size), 1)
    c = rng.choice([0, 0, 1, -1, 2], size)
    c[0] = rng.choice([1, -1, 2])
    high = np.where(c == 2, x + np.round(rng.uniform(0.2, 2, size), 1), x)
    late, shut = rng.random(size) < 0.4, rng.random(size) < 0.4
    tl = np.where(late, np.round(x - rng.uniform(0.1, 1, size), 1), -INF)
    tr = np.where(shut, np.round(high + rng.uniform(0.1, 1, size), 1), INF)
    n = rng.integers(1, 5, size)
    x, high, tl, tr = (v * units for v in (x, high, tl, tr))
    given = [[p, q] if k == 2 else p for p, q, k in zip(x, high, c)]
    start = np.where(c == -1, tl, x)
    end = np.where(c == 1, tr, high)
    data = dict(x=given, c=c, n=n, tl=tl, tr=tr)
    return data, (start, end, tl, tr, n)


def _highest_elsewhere(rows, rng):
    """The highest log-likelihood on a grid and at random places, the best of
    them followed uphill."""
    ends = np.concatenate(rows[:4])
    ends = np.unique(ends[np.isfinite(ends)])
    wide = ends[-1] - ends[0]
    far = wide * np.geomspace(1e-3, 1e5, 25)
    some = rng.uniform(ends[0] - wide, ends[-1] + wide, 60)
    places = np.concatenate([ends, ends[0] - far, ends[-1] + far, some])
    a, b = (v.ravel() for v in np.meshgrid(places, places))
    a, b = a[a < b], b[a < b]
    values = _log_likelihood(rows, a, b)
    order = np.argsort(-values)[:6]
    best = float(values[order[0]])
    for k in order:
        at, value, step = np.array([a[k], b[k]]), values[k], 0.1 * wide
        while step > 1e-9 * wide and np.isfinite(value):
            tries = at + step * rng.normal(size=(60, 2))
            tries = tries[tries[:, 0] < tries[:, 1]]
            found = _log_likelihood(rows, *tries.T)
            j = int(np.argmax(found))
            if found[j] > value + 1e-12 * max(1.0, abs(value)):
                at, value = tries[j], found[j]
            else:
                step *= 0.4
        best = max(best, float(value))
    return best


def _fit(data, **more):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Uniform.fit(**data, **more)


@pytest.mark.parametrize("seed", range(60))
def test_nothing_is_higher_than_the_fit(seed):
    rng = np.random.default_rng([2524, seed])
    data, rows = _sample(rng)
    highest = _highest_elsewhere(rows, rng)
    try:
        model = _fit(data)
    except NoFiniteMaximumError as refusal:
        # (a limit, or many as good: nothing found may be clearly below what
        # is found further on)
        assert "Uniform likelihood has no" in str(refusal)
        return
    own = float(_log_likelihood(rows, *model.params)[0])
    assert -model.neg_ll() == pytest.approx(own, abs=1e-9)
    assert own >= highest - 1e-6
    assert model.optimizer == "direct"
    assert model.maximum in ("verified", "not proven")


def test_failures_and_one_unit_still_running():
    # log(b - 12) - 4 log(b - 3) is highest at b = 15
    model = sp.Uniform.fit([3, 5, 9, 12], c=[0, 0, 0, 1])
    np.testing.assert_allclose(model.params, [3, 15], rtol=1e-14)
    assert model.maximum == "verified"
    assert model.maximum_exists is True
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "exactly")
    check = model.maximum_check()
    assert check.status == "proven"
    assert check.theorem.startswith("proofs/uniform_any: Theorem")


def test_two_peaks_are_both_given():
    # (the example of docs/proofs/uniform_any.rst)
    data = dict(
        x=[8, 26, 5, 19],
        c=[0, 0, 1, 1],
        n=[1, 1, 6, 5],
        tl=[-INF, 24, 4, 8],
    )
    with pytest.warns(UserWarning, match="hardly tells the two apart"):
        model = sp.Uniform.fit(**data)
    first, second = model.solution.optima
    np.testing.assert_allclose(first.params, [8, 26])
    np.testing.assert_allclose(second.params, [8, 34.79436], rtol=1e-6)
    assert second.below_best == pytest.approx(0.0040807, rel=1e-3)
    assert model.solution.count_optima().how == "at least"
    table = model.solution.compare()
    assert table.loc["in_95_region"].isna().all()
    assert _read_back(model, False).solution.optima[1].below_best > 0


def test_parameters_changed_by_hand_are_not_proven():
    model = sp.Uniform.fit([3, 5, 9, 12], c=[0, 0, 0, 1])
    model.params = np.array([3.0, 14.0])
    assert model.maximum_check().status != "proven"


def test_work_that_is_not_enough_is_told(monkeypatch):
    from surpyval.univariate.parametric.fitters import direct_uniform

    whole = direct_uniform.solve
    monkeypatch.setattr(
        direct_uniform, "solve", lambda rows, budget: whole(rows, budget / 1e7)
    )
    data = dict(x=[3, 5, 9, 12, 7], c=[0, 0, 0, 1, -1], tl=[1, 2, 1, 2, 1])
    model = sp.Uniform.fit(**data)
    monkeypatch.undo()
    assert model.maximum == "not proven"
    assert model.maximum_gap is None
    # (asked again, with the work that it takes)
    assert model.maximum_check().status == "proven"


@pytest.mark.parametrize("unit", [1e-6, 1e-3, 1e3, 1e6])
def test_the_unit_of_time_changes_nothing(unit):
    x, c = np.array([3.0, 5, 9, 12, 7]), [0, 0, 0, 1, -1]
    plain = sp.Uniform.fit(x, c=c, tl=[1, 2, 1, 2, 1])
    other = sp.Uniform.fit(x * unit, c=c, tl=np.array([1, 2, 1, 2, 1]) * unit)
    np.testing.assert_allclose(other.params, plain.params * unit, rtol=1e-9)
    assert other.maximum == plain.maximum


def test_weights_count_as_units_do():
    x, c = [3, 5, 9, 12, 7], [0, 0, 0, 1, -1]
    counts = [2, 1, 3, 4, 1]
    as_counts = sp.Uniform.fit(x, c=c, n=counts)
    as_weights = _fit(dict(x=x, c=c, w=counts))
    np.testing.assert_allclose(as_weights.params, as_counts.params, rtol=1e-9)
    assert as_weights.optimizer == "direct"


@pytest.mark.parametrize("end", [1e13, 1e15, 1e18])
def test_a_window_end_written_for_none_is_as_none(end):
    x, c = [3, 5, 9, 12, 7], [0, 0, 0, 1, -1]
    plain = sp.Uniform.fit(x, c=c, tl=[1, 2, 1, 2, 1])
    other = sp.Uniform.fit(x, c=c, tl=[1, 2, 1, 2, 1], tr=end)
    np.testing.assert_allclose(other.params, plain.params, rtol=1e-6)


#: Rows that no single Uniform is the best for, and what the refusal says
NONE = {
    "many hold every row": (dict(x=[3, 5], c=[1, -1]), "no single best"),
    "ranges that only touch": (
        dict(x=[[1, 4], [4, 6]], c=[2, 2]),
        "no single best",
    ),
    "a failure where the ranges meet": (
        dict(x=[5, 5, 5], c=[0, 1, -1]),
        "no maximum",
    ),
    "ever wider, level but for rounding": (
        dict(x=[9, 1, 5], c=[1, 0, 1], tl=[8, -3, 3], tr=[INF, 5, 7]),
        "no maximum .* an ever wider Uniform",
    ),
    "a failure at the end of its window": (
        dict(x=[3, 5, 4], c=[0, 0, 1], tr=[3, INF, INF]),
        "no maximum",
    ),
}


@pytest.mark.parametrize("name", NONE)
def test_no_single_best_answer_is_refused_with_the_reason(name):
    data, said = NONE[name]
    with pytest.raises(NoFiniteMaximumError, match=said):
        sp.Uniform.fit(**data)


@pytest.fixture(scope="module")
def solved():
    return sp.Uniform.fit([3, 5, 9, 12, 7], c=[0, 0, 0, 1, -1])


def _read_back(model, with_data):
    saved = json.loads(json.dumps(model.to_dict(with_data=with_data)))
    return sp.Parametric.from_dict(saved)


@pytest.mark.parametrize("how", ["fit", "saved", "saved with data"])
def test_the_estimates_are_there_and_every_bound_is_refused(solved, how):
    model = solved
    if how != "fit":
        model = _read_back(solved, how == "saved with data")
    a, b = model.params
    assert model.maximum == solved.maximum
    assert model.sf(8) == pytest.approx((b - 8) / (b - a))
    assert model.ff(8) == pytest.approx((8 - a) / (b - a))
    assert model.qf(0.25) == pytest.approx(a + 0.25 * (b - a))
    assert model.mean() == pytest.approx((a + b) / 2)
    assert np.isfinite(model.aic())
    kinds = ("wald", "lr", "bootstrap", "bca", "exact")
    asked = [
        lambda kind: model.cb([5], method=kind),
        lambda kind: model.param_cb("a", method=kind),
        lambda kind: model.quantile_cb(0.5, method=kind),
        lambda kind: model.mean_cb(method=kind),
        lambda kind: model.rmst_cb(8, method=kind),
        lambda kind: model.mrl_cb([4], method=kind),
        lambda kind: model.standard_errors(),
        lambda kind: model.covariance(),
    ]
    for kind in kinds:
        for ask in asked:
            with pytest.raises(ValueError, match="only the estimates are"):
                ask(kind)
    if how != "saved":
        with pytest.raises(ValueError, match="only the estimates are"):
            model.bootstrap(n_boot=5)


def test_it_is_not_ranked_beside_others_on_censored_rows():
    x, c = [3, 5, 9, 12, 6, 7, 8], [0, 0, 0, 1, 0, 0, 1]
    with pytest.warns(UserWarning, match="Uniform .*not compared"):
        best = sp.fit_best(x, c=c, include=["Uniform", "Weibull"])
    assert best.dist.name == "Weibull"


def test_a_uniform_inside_another_model_is_refused_as_before():
    x, c = [3, 5, 9, 12, 6, 7, 8, 4], [0, 0, 0, 1, 0, 0, 1, 0]
    refused = pytest.raises(ValueError, match="does not support censored")
    with refused:
        sp.MixtureModel.fit(x, c=c, dist=sp.Uniform, m=2)
    with refused:
        sp.PH(sp.Uniform).fit(x, np.arange(8.0), c=c)


def test_other_ways_to_fit_are_as_they_were():
    x, c = [3, 5, 9, 12, 6, 7, 8], [0, 0, 0, 1, 0, 0, 1]
    for how in ("MPS", "MPP"):
        assert sp.Uniform.fit(x, c=c, how=how).optimizer != "direct"
    assert sp.Uniform.fit(x, c=c, lfp=True).optimizer == "closed-form"
    assert _fit(dict(x=x, c=c), fixed={"a": 1}).optimizer != "direct"
    with pytest.raises(ValueError, match="cannot be offset"):
        sp.Uniform.fit(x, c=c, offset=True)


#: Rows on which the best place, or its refusal, hung on the last digits, and
#: the best ends (``None``: many are equally good)
NEAR = {
    "an end a rounding away from the first or last row": (
        dict(xl=[4, 2, 1, 9, 9, 8, 2, 0, 4], xr=[4, 3, 2, 9, 9, 10, 5, 0, 4]),
        [0, 9],
    ),
    "the same with fewer rows": (
        dict(xl=[7, 7, 2, 8, 5, 3], xr=[7, 9, 2, 8, 5, 3]),
        [2, 8],
    ),
    "level along a line that the ends do not follow": (
        dict(
            xl=[1, 1, 5, 1, 1, 5],
            xr=[5, 5, 8, 5, 5, 8],
            n=[6, 1, 5, 3, 3, 3],
        ),
        None,
    ),
    "level with a unit still running": (
        dict(xl=[6.447, 9.667], xr=[9.667, INF], n=[12, 4]),
        None,
    ),
    "every row touches one age": (
        dict(xl=[-INF, 0, -INF], xr=[0, 3, 0], tr=[2, 4, 4]),
        [-5.274917, 3],
    ),
    "running and found failed": (
        dict(xl=[3, 5, 9, 12, -INF], xr=[3, 5, 9, INF, 7]),
        [3, 14.25],
    ),
}


@pytest.mark.parametrize(
    "unit, shift",
    [
        *((unit, by) for unit in (1.0, 1e-6, 1e6) for by in (0, 1, -7)),
        *((1.0, by) for by in (1e9, 1e13, -1e13)),
    ],
)
@pytest.mark.parametrize("name", NEAR)
def test_the_last_digits_decide_nothing(name, unit, shift):
    data, ends = NEAR[name]
    moved = {
        key: v if key == "n" else (np.array(v, dtype=float) + shift) * unit
        for key, v in data.items()
    }
    if ends is None:
        with pytest.raises(NoFiniteMaximumError, match="no single best"):
            sp.Uniform.fit(**moved)
        return
    model = sp.Uniform.fit(**moved)
    # (at 1e13 the ages have no digits past the second decimal)
    apart = 1e-5 if abs(shift) < 1e10 else 0.01
    np.testing.assert_allclose(model.params / unit - shift, ends, atol=apart)
    assert model.maximum == "verified"


def test_a_weighted_fit_speaks_of_no_robust_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Uniform.fit([3, 5, 9, 12], c=[0, 0, 0, 1], w=[1, 2, 1, 1])
    assert "no covariance" in repr(model) and "robust" not in repr(model)


def _said(data):
    """The ends that a fit has, or the start of what it is refused with."""
    try:
        return _fit(data).params
    except NoFiniteMaximumError as refusal:
        return str(refusal).split(" on this data")[0]


@pytest.mark.parametrize("seed", range(40))
def test_the_answer_moves_with_the_ages(seed):
    """Shifted, in another unit, turned round, or with the ends that are none
    written as far ones on both sides."""
    rng = np.random.default_rng([25240, seed])
    given, _ = _sample(rng)
    pair = [v if isinstance(v, list) else [v, v] for v in given["x"]]
    low, high = np.array(pair, dtype=float).T
    c = given["c"]
    rows = dict(
        xl=np.where(c == -1, -INF, low),
        xr=np.where(c == 1, INF, high),
        tl=given["tl"],
        tr=given["tr"],
    )
    said = _said(dict(rows, n=given["n"]))

    def moved(by, unit):
        out = {name: (v + by) * unit for name, v in rows.items()}
        if unit < 0:
            out = dict(xl=out["xr"], xr=out["xl"], tl=out["tr"], tr=out["tl"])
        return dict(out, n=given["n"])

    first = float(np.min(low))
    for by, unit in ((-first, 1.0), (1e10, 1.0), (0.0, 1e-9), (3.3, -0.3)):
        again = _said(moved(by, unit))
        if isinstance(said, str):
            assert again == said, (by, unit)
        else:
            back = np.sort(np.asarray(again) / unit - by)
            np.testing.assert_allclose(back, said, rtol=1e-4, atol=1e-4)
    far = dict(
        rows,
        tl=np.where(np.isinf(rows["tl"]), -1e15, rows["tl"]),
        tr=np.where(np.isinf(rows["tr"]), 1e15, rows["tr"]),
        n=given["n"],
    )
    again = _said(far)
    if isinstance(said, str):
        assert again == said
    else:
        np.testing.assert_allclose(again, said, rtol=1e-6, atol=1e-6)


def test_nothing_is_fitted_on_the_way_to_a_limit():
    # (the units found failed have the lower mean age: Theorem 3 (d). Seen
    # from the other side a law 1e13 wide was the fit)
    low = [6.656044516, 4.40372095, 7.790555338, -INF]
    high = [INF, INF, INF, 2.7365561]
    n = [3, 7, 6, 3]
    turned = dict(xl=-np.array(high), xr=-np.array(low))
    for rows in (dict(xl=low, xr=high), turned):
        with pytest.raises(NoFiniteMaximumError, match="ever wider"):
            sp.Uniform.fit(**rows, n=n)


def test_one_failure_among_millions():
    # (b is N / (failures) times as far as the running units: no width of a
    # law says that it is on its way to a limit)
    n = [1, 5_000_000]
    for more in ({}, {"tl": [0, 0]}, {"tl": [-INF, 2]}):
        model = sp.Uniform.fit([3, 5], c=[0, 1], n=n, **more)
        np.testing.assert_allclose(model.params, [3, 10000005], rtol=1e-12)
        assert model.maximum == "verified"
        assert model.maximum_exists is True
        assert model.solution.count_optima().how == "exactly"
    mirror = sp.Uniform.fit([-3, -5], c=[0, -1], n=n, tr=[0, 0])
    np.testing.assert_allclose(mirror.params, [-10000005, -3], rtol=1e-12)
    # late entry: Theorem 4 has a best answer, which the search finds
    late = _fit(dict(x=[3, 5], c=[0, 1], n=n, tl=[0, 4]))
    assert late.maximum_exists is True and late.b > 1e6


@pytest.mark.parametrize("seed", range(40))
def test_one_equation_gives_what_the_search_does(seed, monkeypatch):
    from surpyval.univariate.parametric.fitters import (
        direct_uniform,
        uniform_search,
    )

    rng = np.random.default_rng([25241, seed])
    size = int(rng.integers(2, 12))
    x = np.round(rng.uniform(1, 9, size), int(rng.integers(0, 3)))
    c = (rng.random(size) < 0.5).astype(int)
    c[:2] = 0, 1
    sign = rng.choice([-1, 1])
    data = sp.SurpyvalData(sign * x, sign * c, rng.integers(1, 30, size))
    solved = direct_uniform.found_for(data)
    monkeypatch.setattr(uniform_search, "_by_one_equation", lambda *rows: None)
    searched = direct_uniform.found_for(data)
    assert (solved.exists, solved.level) == (searched.exists, searched.level)
    if solved.peaks:
        np.testing.assert_allclose(
            solved.peaks[0], searched.peaks[0], rtol=1e-6
        )


@pytest.mark.parametrize("n", [[1, 1], [3, 2], [1, 3000]])
def test_a_share_at_one_age_has_no_single_best(n):
    # (not "ever wider": each narrow law about 7 with that share is as good)
    with pytest.raises(NoFiniteMaximumError, match="no single best"):
        sp.Uniform.fit(xl=[-INF, 7], xr=[7, INF], n=n)


def test_large_counts_take_no_digits_of_the_root():
    # (three of four failed before 12, whatever the counts)
    x, c = [3, 5, 9, 12], [0, 0, 0, 1]
    for count in (1, 10**6, 10**9):
        model = sp.Uniform.fit(x, c=c, n=[count] * 4)
        np.testing.assert_allclose(model.params, [3, 15], rtol=1e-14)


# -- by spacings in windows --------------------------------------------------


def _spaced(model, x, **kw):
    """The log of the product of spacings of ``model``, from its own chances
    of failure, for failures in one window."""
    low, high = model.ff([kw["tl"], kw["tr"]])
    ages, n = np.asarray(x, dtype=float), np.asarray(kw["n"])
    gaps = np.diff(np.concatenate([[low], model.ff(ages), [high]]))
    tied = np.sum((n - 1) * np.log(model.df(ages)))
    return np.sum(np.log(gaps)) + tied - (n.sum() + 1) * np.log(high - low)


def test_spacings_in_a_window_have_the_best_ends():
    # Wherever both ends are beyond the window the product is level, and the
    # search began there, 1.36 below the best (#2356). Inside it the best ends
    # are where they are without one: the range over the number of failures
    # less 1 beyond the first and the last
    x = [1.5, 3.3, 5.3, 6.5]
    data = dict(n=[4, 1, 4, 4], tl=0.5, tr=8)
    model = sp.Uniform.fit(x, how="MPS", **data)
    np.testing.assert_allclose(model.params, [1.5 - 5 / 12, 6.5 + 5 / 12])
    assert _spaced(model, x, **data) == pytest.approx(-24.977922, abs=1e-6)


def test_spacings_with_an_end_beyond_the_window_say_so():
    # The room that the ages ask for, 5 / 3, is more than the window has
    x, data = [1.5, 3.3, 5.3, 6.5], dict(n=[1] * 4, tl=0.5, tr=8)
    with pytest.warns(UserWarning, match="Many Uniforms have the same") as got:
        model = sp.Uniform.fit(x, how="MPS", **data)
    assert len(got) == 1
    np.testing.assert_allclose(model.params, [0.5, 8])
    for ends in ([0.5, 7.9], [0.6, 8], [0.6, 7.9]):
        other = sp.Uniform.from_params(ends)
        assert _spaced(other, x, **data) < _spaced(model, x, **data)


@pytest.mark.parametrize("held, ends", [("a", [1, 7]), ("b", [1, 7])])
def test_spacings_with_one_end_held_look_inside_the_window(held, ends):
    # log(b - 6.5) - 14 log(b - 1) is highest at b = 6.5 + 5.5 / 13, and the
    # other way round
    x, data = [1.5, 3.3, 5.3, 6.5], dict(n=[4, 1, 4, 4], tl=0.5, tr=8)
    value = dict(zip("ab", ends))[held]
    model = sp.Uniform.fit(x, how="MPS", fixed={held: value}, **data)
    want = [1, 6.5 + 5.5 / 13] if held == "a" else [1.5 - 5.5 / 13, 7]
    np.testing.assert_allclose(model.params, want, rtol=1e-6)


def test_spacings_in_windows_of_their_own():
    x, tl = [1.5, 3.3, 5.3, 6.5], [0.5, 1, 0.5, 0.5]
    with pytest.warns(UserWarning, match="Many Uniforms have the same"):
        model = sp.Uniform.fit(x, n=[1, 1, 2, 1], tl=tl, how="MPS")
    # Every start before 0.5 is as good
    assert model.params[0] == 0.5
    assert model.params[1] == pytest.approx(7.682307, abs=1e-6)
