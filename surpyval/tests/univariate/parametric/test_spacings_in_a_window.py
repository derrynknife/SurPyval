"""Fits by spacings to data seen in one window: the likelihood of made up
rows, whose highest peak is found and proven
(``fitters.spacings_in_a_window``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._other_peaks import OtherPeak
from surpyval.univariate.parametric.fitters import mps as mps_module
from surpyval.univariate.parametric.fitters import (
    spacings_in_a_window as windowed,
)

INF = float("inf")
SEVEN = (
    "Weibull",
    "Gumbel",
    "GumbelLEV",
    "Normal",
    "LogNormal",
    "Logistic",
    "LogLogistic",
)
#: Those of which these ages have no best answer in a window with both ends
NONE = ("Gumbel", "GumbelLEV", "Normal", "Logistic")
X = np.array([3.0, 5.0, 8.0, 9.0, 14.0])
WINDOWS = [(2.0, INF), (-INF, 20.0), (2.0, 20.0)]


def limits(window):
    return {k: v for k, v in zip(("tl", "tr"), window) if np.isfinite(v)}


@pytest.mark.parametrize("law", (*SEVEN, "Gamma"))
@pytest.mark.parametrize("window", WINDOWS)
def test_the_product_is_the_likelihood_of_the_made_up_rows(law, window):
    """Theorem 6, with ties, units running and units found failed."""
    dist = getattr(sp, law)
    x = np.array([3.0, 5.0, 6.0, 8.0, 9.0, 14.0])
    c, n = np.array([0, 0, -1, 1, 0, 0]), np.array([1, 3, 2, 4, 1, 2])
    rows = windowed.made_up_rows(x, c, n, window)
    params = [9.0, 1.7] if dist.support[0] == 0 else [7.0, 3.0]
    if law == "LogNormal":
        params = [2.0, 0.7]
    own = n.sum() * dist.neg_mean_D(x, c, n, *window, *params)
    known = dist._neg_ll_func(rows, *params, 0.0, 0.0, 1.0)
    np.testing.assert_allclose(own, known, rtol=1e-10)


@pytest.mark.parametrize("law", SEVEN)
@pytest.mark.parametrize("window", WINDOWS)
def test_the_highest_is_proven_and_no_search_is_higher(
    law, window, monkeypatch
):
    if window == WINDOWS[2] and law in NONE:
        pytest.skip("these ages have no best answer in both windows")
    dist = getattr(sp, law)
    model = dist.fit(X, how="MPS", **limits(window))
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    assert model.optimizer == "every peak"
    assert model.other_peaks == []
    answer = model.maximum_check()
    assert (answer.status, answer.measure) == ("proven", "MPS")
    assert answer.gap == model.maximum_gap and "in the window" in answer.why
    ceiling = "proofs/counting_peaks: Theorems 10a, 10b and 11"
    if "Normal" in law:
        ceiling = "proofs/counting_peaks: Theorems 13, 14 and 15"
    elif "Logistic" in law:
        ceiling = "proofs/logistic_peaks: Theorems 4, 5, 6, 7 and 8"
    first = "proofs/direct_moments_and_spacings: Theorem 6"
    assert answer.theorem == f"{first}; {ceiling}"
    monkeypatch.setattr(mps_module, "_highest_in_a_window", lambda *a: None)
    known = dist.fit(X, how="MPS", **limits(window))
    assert known.maximum == "not applicable"
    assert model.res.fun <= known.res.fun + 1e-9
    np.testing.assert_allclose(model.params, known.params, rtol=1e-3)


def test_what_is_not_looked_for_is_searched():
    held = sp.Weibull.fit(X, how="MPS", tl=2.0, fixed={"beta": 1.5})
    # (a Weibull with an offset is: ``test_offset_spacings_windows``)
    moved = sp.LogNormal.fit(X, how="MPS", tl=2.0, offset=True)
    other = sp.Gamma.fit(X, how="MPS", tl=2.0)
    for model in (held, moved, other):
        assert model.maximum == "not applicable"
        assert model.optimizer != "every peak"


@pytest.mark.parametrize("law", NONE)
def test_a_product_with_no_highest_point_says_so(law):
    """The GumbelLEV of these ages ran off in silence (#2425)."""
    dist = getattr(sp, law)
    with pytest.warns(UserWarning) as said:
        model = dist.fit(X, how="MPS", tl=2.0, tr=20.0)
    assert len(said) == 1
    message = str(said[0].message)
    assert message.startswith("No finite maximum: ")
    assert "product of spacings keeps increasing" in message
    assert model.maximum == "no finite maximum"
    assert model.maximum_gap is None and model.other_peaks == []
    again = sp.from_dict(model.to_dict())
    assert again.maximum == "no finite maximum"
    with pytest.warns(UserWarning, match="product of spacings has no finite"):
        model.cb(5.0, method="bootstrap", n_boot=10, random_state=1)


def test_a_peak_above_the_limit_is_not_said_to_run_off(monkeypatch):
    """Whatever the likelihood's search says of the made up rows."""
    monkeypatch.setattr(
        mps_module,
        "solve_in_a_window",
        lambda *args: windowed.Windowed(
            np.full(2, np.nan), -11.3, towards="a law"
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(X, how="MPS", tl=2.0, tr=20.0)
    assert model.maximum == "not applicable"


FAR_OUT = [
    (
        "Gumbel",
        {"x": [100.183441, 104.950544, 103.626791], "n": [5, 1, 5]},
        100.0,
        [-105.0871, 63.0535],
        -20.740791,
    ),
    (
        "LogNormal",
        {
            "x": [10.808315, 10.167203, 18.929723, 37.178365, 4.495827],
            "c": [0, -1, 1, -1, 0],
            "n": [2, 1, 2, 2, 1],
        },
        3.80139,
        [-595.79, 28.3294],
        -10.683238,
    ),
]


@pytest.mark.parametrize("law, data, late, params, product", FAR_OUT)
def test_a_peak_far_out_is_kept(law, data, late, params, product):
    """Its chances of failure are next to 1, and their differences have no
    digits left: the family's own product says nothing against the peak, and
    the fit said "No finite maximum" of a highest point that was proven."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, law).fit(**data, tl=late, how="MPS")
    assert model.maximum == "verified"
    np.testing.assert_allclose(model.params, params, rtol=1e-4)
    total = np.sum(data["n"])
    np.testing.assert_allclose(-total * model.res.fun, product, atol=2e-6)


def test_another_function_in_the_place_of_the_familys_is_seen(monkeypatch):
    """By the product where its differences have digits, and by the chances
    where they have none."""
    _, far, late, _, _ = FAR_OUT[0]
    data = [({"x": X}, 2.0), (far, late)]
    for each, tl in data:
        model = sp.Gumbel.fit(**each, tl=tl, how="MPS")
        assert model.optimizer == "every peak"
    own = type(sp.Gumbel).ff
    monkeypatch.setattr(
        type(sp.Gumbel), "ff", lambda s, x, *p: 0.9 * own(s, x, *p)
    )
    for each, tl in data:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.Gumbel.fit(**each, tl=tl, how="MPS")
        assert model.optimizer != "every peak"


def test_another_product_in_the_place_of_the_familys_is_seen(monkeypatch):
    """With the family's own chances."""
    kind = type(sp.Weibull)
    own = kind.neg_mean_D
    monkeypatch.setattr(kind, "neg_mean_D", lambda s, *a: 1.01 * own(s, *a))
    model = sp.Weibull.fit(X, how="MPS", tl=2.0)
    assert model.optimizer != "every peak"
    assert model.maximum == "not applicable"


def test_the_others_of_a_peak_that_the_fit_is_not_at_are_not_told(
    monkeypatch,
):
    """The search ended higher than the peak that was found."""
    real = mps_module.solve_in_a_window

    def lower(dist, rows):
        found = real(dist, rows)
        params = found.params * 1.2
        return found._replace(
            params=params,
            log_product=windowed.log_product(dist, rows, params),
            gap=None,
            other_peaks=(OtherPeak(np.array([20.0, 0.5]), 0.1),),
        )

    best = sp.Weibull.fit(X, how="MPS", tl=2.0)
    monkeypatch.setattr(mps_module, "solve_in_a_window", lower)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(X, how="MPS", tl=2.0)
    np.testing.assert_allclose(model.params, best.params, rtol=1e-4)
    assert model.optimizer != "every peak" and model.other_peaks == []


@pytest.mark.parametrize("proven", [True, False])
def test_a_higher_answer_without_a_verdict_is_given_with_the_warning(
    proven, monkeypatch
):
    """The highest peak is far above the end of the search for spacings, which
    has no verdict of its own there. It is taken, with a warning where it is
    not proven."""
    real = mps_module.solve_in_a_window
    if not proven:
        monkeypatch.setattr(
            mps_module,
            "solve_in_a_window",
            lambda *a: real(*a)._replace(gap=None, theorem="", passed=False),
        )
    x, n = [1000100.893569, 1000101.018524], [5, 1]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = sp.Logistic.fit(x, n=n, tl=1e6, how="MPS")
    np.testing.assert_allclose(-6 * model.res.fun, 3.070434584, rtol=1e-8)
    if proven:
        assert model.maximum == "verified" and not said
    else:
        assert model.maximum == "not applicable" and len(said) == 1
        assert "did not reach a verified" in str(said[0].message)


@pytest.mark.parametrize("law", ["Weibull", "Normal", "Gamma"])
def test_a_failure_at_the_end_of_the_window_has_no_gap_after_it(law):
    """That gap would be 0 for every law, and no fit could be told from any
    other: each ended with "MPS FAILED". It is left out, and the other gaps
    are as they were."""
    dist = getattr(sp, law)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = dist.fit([4, 7, 9, 12], how="MPS", tr=12.0)
    if law != "Gamma":
        assert model.maximum == "verified"

    def product(params):
        by = dist.ff(np.array([4.0, 7.0, 9.0, 12.0]), *params)
        low = 0.0 if law != "Normal" else -np.inf
        first = by[0] - dist.ff(low, *params)
        return np.log(np.r_[first, np.diff(by)] / by[-1]).sum()

    best = product(model.params)
    assert -4 * model.res.fun == pytest.approx(best, abs=1e-9)
    for i in range(8):
        turn = np.array([np.cos(i * np.pi / 4), np.sin(i * np.pi / 4)])
        assert product(model.params * (1.0 + 1e-3 * turn)) < best


@pytest.mark.parametrize("law", ["Exponential", "Rayleigh"])
def test_a_hazard_that_falls_to_nothing_is_told(law):
    """The search ended at a rate of 1e-6 in silence, where the product is as
    level as at a peak."""
    dist = getattr(sp, law)
    x, tr = ([4, 7, 9, 12], 12.5) if law == "Exponential" else ([9, 11], 11.2)
    said = "No finite maximum.*keeps increasing"
    with pytest.warns(UserWarning, match=said):
        model = dist.fit(x, how="MPS", tr=tr)
    assert model.maximum == "no finite maximum"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert dist.fit([1, 2, 3, 7], how="MPS", tr=8).maximum_check().status


def test_failures_that_can_all_gather_at_one_age():
    with pytest.warns(UserWarning, match="all gather at one age"):
        model = sp.Normal.fit([4, 5, 5, 6], c=[1, 0, 0, -1], tl=1, how="MPS")
    assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("maximum", ["no finite maximum", "unverified"])
@pytest.mark.parametrize("above", [True, False])
def test_what_the_limit_says_of_the_likelihoods_search(
    maximum, above, monkeypatch
):
    """An end without a verdict counts as a peak only above the limits, and
    nothing is said to run off that is above them."""
    rows = windowed.made_up_rows(X, 0 * X, 0 * X + 1, (2.0, 20.0))
    level = -11.300981

    class Fit:
        params = np.array([10.0, 3.0])
        _neg_ll = -level - (0.1 if above else -0.1)
        maximum_gap, other_peaks = None, ()

    Fit.maximum = maximum
    dist = type(sp.Gumbel)("Gumbel")
    monkeypatch.setattr(
        dist, "_fit_from_surpyval_data", lambda *a, **k: Fit, raising=False
    )
    found = windowed.solve_in_a_window(dist, rows)
    if maximum == "unverified" and above:
        assert found.towards is None and not found.passed
    elif maximum == "no finite maximum" and not above:
        assert "falls exponentially" in found.towards
        np.testing.assert_allclose(found.log_product, level, atol=1e-6)
    else:
        assert found is None


def test_a_near_second_peak_is_told_in_the_words_of_the_measure(monkeypatch):
    real = mps_module.solve_in_a_window

    def two(below):
        other = OtherPeak(np.array([20.0, 0.5]), below)
        return lambda *args: real(*args)._replace(other_peaks=(other,))

    monkeypatch.setattr(mps_module, "solve_in_a_window", two(1.5))
    with pytest.warns(UserWarning) as said:
        model = sp.Weibull.fit(X, how="MPS", tl=2.0)
    assert len(said) == 1
    message = str(said[0].message)
    assert "the product of spacings has another peak at alpha = 20" in message
    assert "whose log is only 1.5 lower" in message
    assert "likelihood region" not in message
    assert [peak.below for peak in model.other_peaks] == [1.5]
    # (the likelihood's rule: a fall of 3 in the log is far enough)
    monkeypatch.setattr(mps_module, "solve_in_a_window", two(3.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sp.Weibull.fit(X, how="MPS", tl=2.0)


def test_a_bootstrap_only_searches(monkeypatch):
    """What the fits on the way say nobody reads."""
    model = sp.Weibull.fit(X, how="MPS", tl=2.0)

    def none(*args):
        raise AssertionError("asked")

    monkeypatch.setattr(mps_module, "solve_in_a_window", none)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = model.cb(5.0, method="bootstrap", n_boot=20, random_state=1)
    assert np.all(np.isfinite(found))


def test_a_higher_peak_than_the_search_found_is_taken(monkeypatch):
    """One that is not proven the highest is a better start all the same."""
    real = mps_module.solve_in_a_window
    monkeypatch.setattr(
        mps_module,
        "solve_in_a_window",
        lambda *args: real(*args)._replace(gap=None),
    )
    best = sp.Weibull.fit(X, how="MPS", tl=2.0)
    assert best.optimizer != "every peak"
    minimise = mps_module.fallback_minimize

    def short(*args, **kwargs):
        res = minimise(*args, **kwargs)
        res.x = res.x + 0.5
        res.fun = float(args[0](res.x, *args[2]))
        return res

    monkeypatch.setattr(mps_module, "fallback_minimize", short)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Weibull.fit(X, how="MPS", tl=2.0)
    assert model.optimizer == "every peak"
    assert model.maximum == "not applicable"
    np.testing.assert_allclose(model.params, best.params, rtol=1e-4)
