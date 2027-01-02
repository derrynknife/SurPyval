"""``model.solution.bounds``: every range of values that a likelihood-ratio
test keeps (``docs/proofs/every_range.rst``)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

import surpyval as sp
from surpyval.univariate.parametric._bound_ranges import _as_known
from surpyval.univariate.parametric.fitters import (
    _every_range,
    _truncated_bounds,
    _truncated_edge,
    _truncated_floor,
)
from surpyval.univariate.parametric.fitters._every_range import Range, _joined
from surpyval.utils.errors import NotAvailable

inf = np.inf

#: Three peaks, two of them nearly as high
SEVERAL = dict(
    x=[
        [5, 5],
        [10, 10],
        [10, 10],
        [150, 150],
        [5, 250],
        [5, 250],
        [5, 5],
        [10, 10],
    ],
    c=[-1, -1, -1, -1, 2, 2, 1, 1],
    n=[2, 20, 4, 60, 12, 7, 65, 30],
    tl=[0, 0, 0, 0, 0, 2, 2, 2],
    tr=[600, 30, 600, 600, 600, inf, inf, inf],
)


def fit(**data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Weibull.fit(**data, solve=True)


@pytest.fixture(scope="module")
def several():
    return fit(**SEVERAL)


def best_on(model, value_to_log_alpha, value):
    """The best log-likelihood of all shapes, at one value of the quantity,
    from a fine list of them; written with ``scipy`` apart from the code."""

    def neg_ll(log_b):
        b = np.exp(log_b)
        log_alpha = value_to_log_alpha(value, b)
        with np.errstate(all="ignore"):
            out = -log_likelihood(log_alpha, b)
        return out if np.isfinite(out) else 1e300

    places = np.linspace(np.log(1e-3), np.log(30), 1500)
    heights = [neg_ll(v) for v in places]
    k = int(np.argmin(heights))
    found = minimize_scalar(
        neg_ll,
        bounds=(places[max(k - 1, 0)], places[min(k + 1, 1499)]),
        method="bounded",
        options={"xatol": 1e-9},
    )
    return -min(found.fun, heights[k])


def log_likelihood(log_alpha, b):
    """Of ``SEVERAL``."""
    x = np.array(SEVERAL["x"], dtype=float)
    c, n = np.array(SEVERAL["c"]), np.array(SEVERAL["n"], dtype=float)
    tl, tr = (np.array(SEVERAL[k], dtype=float) for k in ("tl", "tr"))

    def H(t):
        with np.errstate(divide="ignore"):
            return np.where(t > 0, np.exp(b * (np.log(t) - log_alpha)), 0.0)

    def between(a, z):
        return -H(a) + np.log(-np.expm1(-(H(z) - H(a))))

    low = np.where(c == 2, x[:, 0], np.where(c == 1, x[:, 0], tl))
    high = np.where(c == 1, tr, x[:, 1])
    return float(np.sum(n * (between(low, high) - between(tl, tr))))


def test_every_range_of_a_survival(several):
    table = several.solution.bounds("sf", at=100)
    assert list(table.columns) == ["at", "lower", "upper", "optima", "checked"]
    assert list(table["optima"]) == ["fit", "2"]
    assert table["checked"].all()
    ends = table[["lower", "upper"]].to_numpy()
    assert np.allclose(
        ends, [[0.013782, 0.178304], [0.292431, 0.647797]], atol=1e-6
    )
    # The first is the bound, and each peak's value is in its own
    with pytest.warns(UserWarning, match="bounds\\(\\) lists every piece"):
        assert np.allclose(several.cb(100, method="lr"), ends[0], rtol=1e-9)
    compared = several.solution.compare(at=100).loc["sf(100)"]
    assert ends[0, 0] < compared["fit"] < ends[0, 1]
    assert ends[1, 0] < compared[2] < ends[1, 1]


@pytest.mark.parametrize(
    "on, at", [("sf", 100.0), ("qf", 0.1), ("beta", None)]
)
def test_the_ranges_are_the_values_that_the_test_keeps(several, on, at):
    """Against the likelihood written again, at ends and on both sides of
    them, and at values between the ranges."""
    table = several.solution.bounds(on, at)
    level = log_likelihood(
        np.log(several.params[0]), several.params[1]
    ) - 0.5 * chi2.ppf(0.95, 1)

    def height(value):
        if on == "beta":
            found = minimize_scalar(
                lambda v: -log_likelihood(v, value),
                bounds=(-5, 200),
                method="bounded",
            )
            places = np.linspace(-5, 200, 2000)
            k = int(np.argmax([log_likelihood(v, value) for v in places]))
            found = minimize_scalar(
                lambda v: -log_likelihood(v, value),
                bounds=(places[max(k - 1, 0)], places[min(k + 1, 1999)]),
                method="bounded",
                options={"xatol": 1e-10},
            )
            return -found.fun
        if on == "sf":
            log_h = np.log(-np.log(value))
            return best_on(several, lambda v, b: np.log(at) - log_h / b, value)
        log_h = np.log(-np.log1p(-at))
        return best_on(several, lambda v, b: np.log(v) - log_h / b, value)

    ends = np.sort(table[["lower", "upper"]].to_numpy(), axis=0)
    assert len(ends) == 2
    for low, high in ends:
        assert height(low * (1 - 1e-3)) < level < height(low * (1 + 1e-3))
        step = 1e-3 * min(1.0, (1 - high) / high) if on == "sf" else 1e-3
        assert height(high * (1 + step)) < level < height(high * (1 - step))
        for share in (0.2, 0.5, 0.8):
            assert height(low ** (1 - share) * high**share) > level
    between = np.geomspace(ends[0, 1], ends[1, 0], 12)[1:-1]
    assert all(height(v) < level for v in between)


def test_ranges_that_overlap_are_one(several):
    alpha = several.solution.bounds("alpha")
    assert list(alpha["optima"]) == ["fit, 2"]
    assert "at" not in alpha
    low, high = alpha.loc[0, ["lower", "upper"]]
    for peak in several.solution.optima[:2]:
        assert low < peak.params[0] < high
    # At a low enough level the third peak is in, and at a high one only one is
    assert len(several.solution.bounds("beta", alpha_ci=0.5)) == 1
    wide = several.solution.bounds("beta", alpha_ci=1e-3)
    assert sorted(", ".join(wide["optima"]).split(", ")) == ["2", "3", "fit"]


def test_functions_of_the_same_survival_agree(several):
    of = {
        on: several.solution.bounds(on, [20, 300])
        for on in ("sf", "R", "ff", "F", "Hf")
    }
    pd.testing.assert_frame_equal(of["sf"], of["R"])
    pd.testing.assert_frame_equal(of["ff"], of["F"])
    sf = of["sf"]
    assert np.allclose(of["ff"]["lower"], 1 - sf["upper"], rtol=1e-9)
    assert np.allclose(of["Hf"]["upper"], -np.log(sf["lower"]), rtol=1e-9)
    assert list(of["ff"]["optima"]) == list(sf["optima"])


def test_an_age_at_which_every_member_has_one_value(several):
    table = several.solution.bounds("sf", [0, inf])
    assert table[["lower", "upper"]].to_numpy().tolist() == [[1, 1], [0, 0]]
    assert table["optima"].tolist() == ["fit, 2, 3"] * 2


def test_without_solve_the_peaks_are_counted_first():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(**SEVERAL)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = model.solution.bounds("sf", 100)
    assert len(table) == 2
    assert model.solution.count_optima().how == "exactly"


def test_a_range_that_runs_on_to_a_limit_without_a_peak():
    """Failures that are known by the end of their window: a power law, which
    no Weibull is, fits nearly as well."""
    rng = np.random.default_rng([2711, 5])
    x = 10.0 * rng.uniform(size=25) ** (1 / 1.5)
    model = fit(x=x, tr=10.0)
    table = model.solution.bounds("alpha")
    assert table.loc[0, "upper"] == inf and table.loc[0, "checked"]
    assert model.solution.bounds("sf", 5.0).loc[0, "upper"] == 1.0


def test_a_range_without_a_peak():
    """The page's example: the second range runs on to a power law."""
    model = fit(
        x=[[0, 2.072], [2.072, 6.396], [0, 1.809], [1.809, 9094.973]],
        c=[2, 2, 2, 2],
        n=[41, 1, 27, 23],
        tr=[6.396, 6.396, 9094.973, 9094.973],
    )
    assert str(model.solution.count_optima()).startswith("exactly 1")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = model.solution.bounds("beta")
        # (the bound says nothing of it, as it knows of peaks alone)
        bound = model.param_cb("beta", method="lr")
    assert list(table["optima"]) == ["fit", "none"]
    assert table["checked"].all()
    ends = table[["lower", "upper"]].to_numpy()
    assert np.allclose(bound, ends[0])

    def height(b):
        """The best over ``phi``, and that of the power law, which is its
        limit as ``phi`` falls."""

        def neg_ll(phi):
            a, c, r = np.array(
                [
                    [0, 2.072, 6.396],
                    [2.072, 6.396, 6.396],
                    [0, 1.809, 9094.973],
                    [1.809, 9094.973, 9094.973],
                ]
            ).T
            H_a, H_c, H_r = (np.exp(phi) * v**b for v in (a, c, r))
            share = np.exp(-H_a) * -np.expm1(H_a - H_c) / -np.expm1(-H_r)
            return -float(np.dot([41, 1, 27, 23], np.log(share)))

        with np.errstate(all="ignore"):
            places = np.linspace(-60, 5, 1301)
            k = int(np.nanargmin([neg_ll(v) for v in places]))
            near = places[max(k - 1, 0)], places[min(k + 1, 1300)]
            best = minimize_scalar(
                neg_ll, bounds=near, method="bounded", options={"xatol": 1e-10}
            )
        x = np.array([2.072 / 6.396, 1.809 / 9094.973]) ** b
        law = np.dot([41, 27], np.log(x)) + np.dot([1, 23], np.log1p(-x))
        return max(-best.fun, float(law))

    level = height(model.params[1]) - 0.5 * chi2.ppf(0.95, 1)
    for low, high in ends:
        for end, inwards in ((low, 1.001), (high, 0.999)):
            assert height(end * inwards) > level > height(end / inwards)
    between = np.geomspace(ends[1, 1], ends[0, 0], 12)[1:-1]
    assert all(height(b) < level for b in between)


def test_one_range_without_truncation():
    model = sp.Weibull.fit([4, 7, 9, 12, 15, 21], c=[0, 0, 0, 0, 0, 1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        beta = model.solution.bounds("beta")
        sf = model.solution.bounds("sf", [5, 10])
    assert len(beta) == 1 and len(sf) == 2
    assert np.allclose(
        beta[["lower", "upper"]], model.param_cb("beta", method="lr")
    )
    assert np.allclose(sf[["lower", "upper"]], model.cb([5, 10], method="lr"))
    law = sp.LogNormal.fit([4, 7, 9, 12, 15, 21])
    assert list(law.solution.bounds("mu")["optima"]) == ["fit"]


@pytest.mark.parametrize(
    "asked, match",
    [
        (("sf",), "needs `at`: an age"),
        (("qf",), "needs `at`: a share"),
        (("qf", 10), "between 0 and 1"),
        (("beta", 3), "leave `at` out"),
        (("hf", 1), "'on' must be one of"),
        (("sf", np.nan), "`at` is an age"),
        (("sf", [[1, 2]]), "`at` is an age"),
        (("sf", 1, 1.5), "alpha_ci"),
    ],
)
def test_what_is_no_question(several, asked, match):
    with pytest.raises(ValueError, match=match):
        several.solution.bounds(*asked)


def test_models_without_a_list():
    x = [4, 7, 9, 12, 15, 21]
    for model in (
        sp.Gamma.fit(x),
        sp.LogNormal.fit(x, tl=2),
        sp.Weibull.fit(x, c=[0, 0, 0, 0, 1, 1], lfp=True),
    ):
        with pytest.raises(NotAvailable, match=r"cb\(x, on='sf', method='lr"):
            model.solution.bounds("sf", 5)
    with pytest.raises(ValueError, match="MLE"):
        sp.Weibull.fit(x, how="MPS").solution.bounds("sf", 5)
    with pytest.raises(NotAvailable, match="do not come from a fit"):
        sp.Weibull.from_params([3, 4]).solution.bounds("sf", 5)
    with pytest.raises(NotAvailable, match="no list of its ranges"):
        sp.WeibullPH.fit(x, Z=[0, 1, 0, 1, 0, 1]).solution.bounds("sf", 5)


def test_an_end_that_is_not_shown_is_said(several, monkeypatch):
    def left(*args):
        raise _truncated_bounds._Left("for the test")

    monkeypatch.setattr(_every_range._Region, "_shown", left)
    with pytest.warns(UserWarning, match="2 of the 2 ranges on sf were found"):
        table = several.solution.bounds("sf", at=100)
    assert not table["checked"].any()
    assert np.allclose(
        table[["lower", "upper"]],
        [[0.013782, 0.178304], [0.292431, 0.647797]],
        atol=1e-6,
    )


def test_a_count_that_is_not_done_is_said(several, monkeypatch):
    known = several._count_optima()
    monkeypatch.setattr(
        type(several),
        "_count_optima",
        lambda self: known._replace(how="at least"),
    )
    with pytest.warns(UserWarning, match="not shown that every range"):
        several.solution.bounds("beta")


def whole(lower, upper, peaks=()):
    """A range of which all was shown."""
    return Range(lower, upper, (True, True), peaks, (lower, upper))


def test_ranges_are_put_together():
    one, two = whole(0, 1), whole(3, 4)
    assert _joined([one, two]) == [one, two]
    # An end that was shown is one for all: a search that went on from 0.5 to
    # 3.5 does not make the values between 1 and 3 kept
    loose = Range(0.5, 3.5, (False, False), (), (0.5, 0.5))
    assert _joined([one, two, loose]) == [one, two]
    assert _joined([loose, two, one]) == [one, two]
    # One that starts between them is a range of its own, and not checked
    between = Range(2, 3.5, (False, False), (), (2, 2))
    assert _joined([one, two, between]) == [one, two, between]
    # Two that meet, each shown from its start to one end
    low = Range(0, 2.5, (True, False), (), (0, 2.5))
    high = Range(2, 4, (False, True), (), (2, 4))
    assert _joined([low, high]) == [whole(0, 4)]
    # (and with a stretch between the two that was not shown)
    low = Range(0, 2.5, (True, False), (), (0, 1))
    high = Range(2, 4, (False, True), (), (3, 4))
    (both,) = _joined([low, high])
    assert both[:3] == (0, 4, (True, True)) and not both.checked


def test_the_models_own_bound_where_none_was_found():
    loose = Range(1, 2, (False, True), (0,), (1, 2))
    assert _as_known([loose], (0.5, 9)) == [loose._replace(lower=0.5)]
    # Not where one was found, nor for another range, nor into one
    found = loose._replace(sure=(1.5, 2))
    assert _as_known([found], (0.5, 9)) == [found]
    other = whole(3, 4, (1,))
    assert _as_known([other], (0, 9)) == [other]
    beside = whole(0.1, 0.6, (1,))
    assert _as_known([loose, beside], (0.5, 9)) == [loose, beside]


# -- data on which an earlier version was wrong (found by an independent
# reading), with the likelihood written here from its definition


def as_data(rows):
    """Rows ``(l, r, a, c, n)``: in the data because it failed between ``l``
    and ``r``, and known to have failed between ``a`` and ``c``."""
    x, c, n, tl, tr = [], [], [], [], []
    for l, r, a, b, k in rows:  # noqa: E741
        kind = 0 if a == b else 1 if b == r else -1 if a == l else 2
        x.append({0: [a, a], 1: [a, a], -1: [b, b], 2: [a, b]}[kind])
        for to, value in ((c, kind), (n, k), (tl, l), (tr, r)):
            to.append(value)
    return dict(x=x, c=c, n=n, tl=tl, tr=tr)


def as_fit(rows):
    return fit(**as_data(rows))


def heights(rows, b, log_h, age):
    """The log-likelihood of ``rows`` with the shapes ``b`` and ``log_h`` the
    log of the cumulative hazard at ``age``."""
    b, log_h = np.broadcast_arrays(np.asarray(b, float), log_h)

    def log_share(p, q):
        """Of those alive at ``p`` who fail by ``q``, in logs."""
        if q == inf:
            return np.zeros(b.shape)
        H = np.exp(log_h + b * np.log(q / age))
        gone = -np.expm1(b * np.log(p / q)) if p > 0 else 1.0
        return np.log(-np.expm1(-H * gone))

    out = np.zeros(b.shape)
    with np.errstate(all="ignore"):
        for l, r, a, c, n in rows:  # noqa: E741
            lived = -np.exp(log_h + b * np.log(a / age)) if a > 0 else 0.0
            entry = -np.exp(log_h + b * np.log(l / age)) if l > 0 else 0.0
            if a == c:
                own = np.log(b / a) + log_h + b * np.log(a / age) + lived
            else:
                own = lived + log_share(a, c)
            out = out + n * (own - entry - log_share(l, r))
    return np.where(np.isnan(out), -inf, out)


GAP = [(6.09, 12.82, 6.09, 7.46, 5), (0, 6.09, 0, 5.68, 61)]
GAP += [(0, inf, 6.09, inf, 1)]


def test_a_step_over_rejected_values_is_taken_back():
    """From next to the flat law a step went over the shapes from 0.15 to 0.85
    to those round the fit: one range from 0, called checked."""
    model = as_fit(GAP)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = model.solution.bounds("beta")
    assert list(table["optima"]) == ["fit", "none"]
    assert table["checked"].all()
    (low, high), (zero, end) = table[["lower", "upper"]].to_numpy()
    assert zero == 0
    level = heights(
        GAP,
        model.params[1],
        model.params[1] * np.log(6.09 / model.params[0]),
        6.09,
    ) - 0.5 * chi2.ppf(0.95, 1)
    places = np.linspace(-60, 5, 26001)

    def best(b):
        return heights(GAP, b, places, 6.09).max()

    for end, inwards in ((low, 1.001), (high, 0.999), (end, 0.999)):
        assert best(end * inwards) > level > best(end / inwards)
    assert all(best(b) < level for b in np.linspace(0.15, 0.85, 15))
    assert np.allclose(model.param_cb("beta", method="lr"), (low, high))


def test_an_end_next_to_the_flat_law():
    """It was given as the place at which the search began, 7.8e-8."""
    rows = [(0, inf, 3.43, inf, 60), (4.45, 411.96, 5.7, 5.7, 3)]
    rows += [(0, 4.45, 0, 3.43, 3)]
    model = as_fit(rows)
    table = model.solution.bounds("Hf", at=32.417)
    assert table["checked"].all() and len(table) == 2
    end = table["upper"][1]
    top = heights(
        rows,
        model.params[1],
        model.params[1] * np.log(32.417 / model.params[0]),
        32.417,
    )
    level = top - 0.5 * chi2.ppf(0.95, 1)
    shapes = np.geomspace(1e-9, 50, 4000)
    for value, kept in ((0.999 * end, True), (1.001 * end, False)):
        best = heights(rows, shapes, np.log(value), 32.417).max()
        assert (best > level) == kept


ONE_AGE = [(0, inf, 0, 38.52, 1), (1.67, 38.52, 11.61, 38.52, 60)]
ONE_AGE += [(1.63, 38.52, 1.66, 11.61, 2), (1.67, inf, 11.61, 44.12, 25)]
ONE_AGE += [(1.63, inf, 1.63, 11.61, 25)]


def test_a_life_that_comes_to_one_age():
    """11.61 is the one age at which all can have failed. With high shapes
    they do, and alpha comes to it from above: the bound was 0."""
    model = as_fit(ONE_AGE)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        alpha = model.solution.bounds("alpha")
        lives = model.solution.bounds("qf", [0.1, 0.5])
        own = model.param_cb("alpha", method="lr")
    assert alpha["checked"].all() and lives["checked"].all()
    assert len(alpha) == 1 and alpha["lower"][0] == pytest.approx(11.61)
    assert own[0] == pytest.approx(11.61, rel=1e-12)
    top = heights(
        ONE_AGE,
        model.params[1],
        model.params[1] * np.log(11.61 / model.params[0]),
        11.61,
    )
    level = top - 0.5 * chi2.ppf(0.95, 1)
    shapes = np.geomspace(1e-3, 1e9, 20000)
    for share, low in ((1 - np.exp(-1), 11.61), (0.5, lives["lower"][1])):
        log_h = np.log(-np.log1p(-share))
        # At the age itself no shape will do, and just past it a high one does
        assert low == pytest.approx(11.61, rel=1e-12)
        assert heights(ONE_AGE, shapes, log_h, 11.61).max() < level
        past = heights(ONE_AGE, shapes, log_h, 11.61 * (1 + 1e-6))
        assert past.max() > level


def test_the_ceiling_over_high_shapes_at_one_age():
    """Theorem 6, at shapes up to a million."""
    model = as_fit(ONE_AGE)
    data = _truncated_floor.data_of(model.surv_data)
    place = int(np.searchsorted(data.age * data.unit, 11.61))
    for log_h in (-3.0, -0.5, 0.0, 1.0):
        line = _truncated_floor.Line(data, 0.0, 0.0, 1.0, log_h, 0.0, place)
        last = inf
        for b in (2.0, 5.0, 20.0, 100.0):
            top = _truncated_floor.ceiling_to_one_age(line, b)
            seen = heights(ONE_AGE, np.geomspace(b, 1e6, 3000), log_h, 11.61)
            assert seen.max() <= top + 1e-9 and top <= last
            last = top
        # (it comes to the height of the limit)
        assert seen[-1] == pytest.approx(top, abs=1e-6)
    # Not for a line of another kind
    other = _truncated_floor.Line(data, 0.0, 0.0, 1.0, 0.0, 0.0)
    assert _truncated_floor.ceiling_to_one_age(other, 5.0) == inf


def test_a_window_that_ends_at_the_one_age():
    """The floor to the limit of one age also where a window ends there."""
    t = 8.0
    rows = [(2.0, t, 5.0, t, 3), (0, t, 5.0, t, 9), (0, inf, 0, t, 6)]
    rows += [(0, inf, t, inf, 7), (3.0, 20.0, 5.0, 20.0, 8)]
    data = _truncated_floor.data_of(sp.SurpyvalData(**as_data(rows)))
    k = int(np.searchsorted(data.age * data.unit, t))
    assert _truncated_edge.arcs(data)[-1].name == "one age"
    for b in (2.0, 8.0, 40.0):
        for log_h in (-1.0, 0.0, 0.7):
            phi = log_h - b * float(data.y.mid[k])
            floor = _truncated_floor.floor_to_one_age(data, k, b, phi)
            seen = heights(rows, np.geomspace(b, 1e5, 3000), log_h, t)
            assert floor <= seen.min() + 1e-9
            # (it was minus infinity at any shape)
            assert floor > -inf or b < 40


def test_bounds_that_were_searched_for_are_not_checked():
    """One piece without truncation, however its ends were found."""
    model = sp.Weibull.fit([1, 1000])
    with pytest.warns(UserWarning, match="range on qf was found by a search"):
        table = model.solution.bounds("qf", 0.9, alpha_ci=1e-8)
    assert list(table["optima"]) == ["fit"] and not table["checked"].any()
    # Units that were only looked at once: left to the searches
    status = sp.Weibull.fit(
        [2, 3, 4, 5, 6, 7, 8, 9], c=[1, -1, 1, 1, -1, 1, -1, -1]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = status.solution.bounds("sf", [3, 5])
        own = status.cb([3, 5], method="lr")
    assert np.allclose(table[["lower", "upper"]], own)


def test_a_count_that_is_not_ended_is_made_once():
    """It listed the same peak again at each asking."""
    rows = [(7.25, 158.37, 19.1, 52.79, 1), (0, inf, 0, 52.79, 60)]
    model = as_fit([*rows, (0, inf, 0, 19.1, 25)])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = model.solution.count_optima()
        listed = len(model.solution.optima)
        for _ in range(2):
            assert model.solution.count_optima() == first
    assert len(model.solution.optima) == listed


def far_window(end):
    """Two peaks, the other (``beta`` 89) where ``H`` at the end of a window,
    ``(end / 113) ** 89``, can be past the largest number."""
    return dict(
        x=[
            [112.81, 112.81],
            [110.94, 112.81],
            [92.78, 92.78],
            [112.81, 112.81],
            [112.81, 112.81],
            [110.94, 110.94],
            [110.94, 110.94],
        ],
        c=[1, 2, 1, 1, -1, 1, -1],
        n=[60, 25, 25, 10, 25, 1, 1],
        tl=[110.94, 92.78, 0, 0, 0, 92.78, 0],
        tr=[116.74, 116.74, end, end, 116.74, end, end],
    )


@pytest.mark.parametrize("on, at", [("beta", None), ("alpha", None)])
def test_a_peak_whose_hazard_is_past_the_largest_number(on, at):
    # (4e5 is an age that no unit could have come to: the window is as good
    # as open)
    each = []
    for end in (4e5, inf):
        model = fit(**far_window(end))
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            each.append(model.solution.bounds(on, at, alpha_ci=0.2))
    far, none = each
    assert list(far["optima"]) == ["fit", "2"]
    assert far["checked"].all()
    ends = ["lower", "upper"]
    assert np.allclose(far[ends], none[ends], rtol=1e-6)


def test_a_log_likelihood_past_the_largest_number():
    b, alpha, seen = 89.3, 113.42, []
    at = _truncated_floor._column(np.zeros(1))
    for end in (4e5, inf):
        data = _truncated_floor.data_of(fit(**far_window(end)).surv_data)
        phi = -b * np.log(alpha / data.unit)
        look = _truncated_edge.Likelihood(data).at(b, phi)
        line = _truncated_floor.Line(data, 0.0, b, 0.0, phi, 1.0)
        assert np.any(line._parts(at)[1].hi == inf) == (end < inf)
        held = line.value(at)
        assert held.lo[0] - 1e-9 <= look.value <= held.hi[0] + 1e-9
        assert held.hi[0] - held.lo[0] < 1e-8
        assert np.all(np.isfinite(look.slope))
        seen.append(look)
    assert seen[0].value == pytest.approx(seen[1].value, abs=1e-9)
    assert np.allclose(seen[0].second, seen[1].second, rtol=1e-9)


def test_a_peak_whose_height_is_not_known_is_said(monkeypatch):
    model = fit(**far_window(inf))
    at = _truncated_edge.Likelihood.at

    def lost(self, b, phi):
        seen = at(self, b, phi)
        # (at the other peak itself)
        here = b == float(model._other_peaks[0].params[1])
        return seen._replace(value=-inf) if here else seen

    monkeypatch.setattr(_truncated_edge.Likelihood, "at", lost)
    with pytest.warns(UserWarning, match="not shown that every range"):
        model.solution.bounds("beta", alpha_ci=0.2)


#: The best is at beta = 7.07, and the members next to beta = 0, whose alpha
#: is anything, fit nearly as well
ANY_ALPHA = dict(
    x=[405.3, 205.3, 201, 435.6],
    c=[1, -1, -1, -1],
    n=[132, 26, 3, 130],
    tl=[201, 201.3, 0, 0],
    tr=[435.3, 635.6, 635.6, 635.6],
)


def test_a_bound_has_the_values_of_members_next_to_a_limit():
    model = fit(**ANY_ALPHA)

    def loss(alpha, beta):
        def H(t):
            return (np.asarray(t, dtype=float) / alpha) ** beta

        def between(a, z):
            return -H(a) + np.log(-np.expm1(-(H(z) - H(a))))

        low, high = [405.3, 201.3, 0, 0], [435.3, 205.3, 201, 435.6]
        x = ANY_ALPHA
        each = between(low, high) - between(x["tl"], x["tr"])
        return -2 * np.sum(np.array(x["n"]) * each)

    # (by hand: these fit too well to be ruled out)
    best = loss(*model.params)
    for alpha in (1.0, 300.0, 1e4):
        assert loss(alpha, 1e-6) - best < 2 < chi2.ppf(0.95, 1)
    for ends in (
        model.param_cb("alpha", method="lr"),
        model.solution.bounds("alpha")[["lower", "upper"]].to_numpy()[0],
    ):
        assert list(ends) == [0, inf]
    # beta itself is in two pieces, and the bound is the one round the fit
    table = model.solution.bounds("beta")
    assert list(table["optima"]) == ["fit", "none"]
    own = model.param_cb("beta", method="lr")
    assert np.allclose(own, table[["lower", "upper"]].to_numpy()[0])


def test_a_saved_model_lists_them_too(several):
    back = sp.from_dict(several.to_dict(with_data=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = back.solution.bounds("beta")
    pd.testing.assert_frame_equal(table, several.solution.bounds("beta"))
