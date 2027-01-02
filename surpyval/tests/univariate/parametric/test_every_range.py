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

    monkeypatch.setattr(_every_range._Region, "end", left)
    with pytest.warns(UserWarning, match="2 of the 2 ranges on sf was found"):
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


def test_ranges_are_put_together():
    both = (True, True)
    one, two = Range(0, 1, both, ()), Range(3, 4, both, ())
    assert _joined([one], two) == [one, two]
    over = Range(0.5, 3.5, (False, False), ())
    assert _joined([one, two], over) == [Range(0, 4, both, ())]
    # The model's own bound widens what was not shown, and nothing else
    loose = Range(1, 2, (False, True), (0,))
    assert _as_known(loose, (0.5, 9)) == loose._replace(lower=0.5)
    assert _as_known(two._replace(peaks=(1,)), (0, 9)).lower == 3


def test_a_saved_model_lists_them_too(several):
    back = sp.from_dict(several.to_dict(with_data=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = back.solution.bounds("beta")
    pd.testing.assert_frame_equal(table, several.solution.bounds("beta"))
