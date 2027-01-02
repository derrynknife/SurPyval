"""A Gompertz fitted to units inspected once, whose hazard falls over the
first few ages: the search went past the peak, to where the likelihood is
level."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError

#: 150 units inspected once: still running (+) or found failed (-).
AGES = """
3.869 2.83 27.494 27.72 9.566 28.226 63.5 4.607 18.022 25.587 1.457
7.806 3.532 5.913 14.965 1.743 3.369 11.473 3.178 32.531 44.265 23.46
6.383 4.228 9.383 3.523 2.3 9.075 3.866 14.083 1.321 1.484 1.181 7.31
4.203 41.693 0.206 18.749 6.889 6.842 1.295 50.154 15.577 3.763 52.79
2.942 4.229 1.984 7.502 0.967 7.06 70.803 40.021 10.605 27.747 2.014
11.317 14.561 10.132 1.636 18.367 0.614 10.486 242.504 7.301 28.574
23.98 3.493 27.374 15.823 0.218 56.136 15.608 9.432 2.22 51.757 1.951
36.686 15.194 3.22 22.261 8.412 9.548 8.046 57.234 0.598 50.663 21.844
5.48 78.574 2.154 8.537 7.196 20.785 15.498 123.883 16.339 3.492 2.806
9.558 3.7 8.24 11.467 2.676 4.49 1.633 12.801 3.217 3.004 3.299 18.352
9.951 57.945 12.687 5.674 14.394 9.298 2.358 2.188 30.605 25.931 9.636
5.238 17.928 3.718 12.055 3.699 251.223 29.137 0.826 2.991 2.06 6.936
3.195 3.218 7.702 11.009 8.188 0.696 1.784 2.954 5.7 15.698 26.471
26.37 8.146 5.973 38.55 7.279 6.538
"""
FOUND = """
+----++-++++++-+---+-++---+--++--+-+---+-+---++-+-+---++-------+++-++-
+-------++-++-+--++--+-++++++-++--+-+-----+-+---+---+-----+-++--+--++-
--+-++--++
"""


def test_a_finite_answer_is_not_left_for_a_share_that_fails_at_once():
    # It said "no finite maximum" at a shape of -11,000, 0.003 lower.
    x = np.array(AGES.split(), dtype=float)
    c = np.array([1 if v == "+" else -1 for v in "".join(FOUND.split())])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Gompertz.fit(x, c)
    assert model.neg_ll() == pytest.approx(102.631785, abs=2e-4)
    np.testing.assert_allclose(model.params, [-11.33, 9.487], rtol=5e-3)


@pytest.mark.parametrize("unit", [0.01, 1.0, 100.0])
def test_the_peak_is_found_in_any_unit_of_age(unit):
    # It ended at a shape of -423 for ages from 5 to 11,000, 0.36 lower, and
    # said nothing.
    rng = np.random.default_rng(252)
    n = int(rng.choice([8, 20, 50, 150]))
    shape = rng.choice([0.5, 0.8, 1.5])
    rng.choice([0.01, 1, 100])
    x = np.round(10 * rng.weibull(shape, n) + 0.05, 2) * unit
    c = rng.choice([1, -1], n)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.Gompertz.fit(x, c)
    assert model.neg_ll() == pytest.approx(103.5994455, abs=1e-6)
    np.testing.assert_allclose(
        model.params * unit, [-8.34394, 6.07642], rtol=1e-4
    )


def test_a_sample_without_such_a_peak_keeps_its_answer():
    # Where the likelihood is highest in the limit a lower peak is not taken
    # for it.
    rng = np.random.default_rng(237)
    n = int(rng.choice([8, 20, 50, 150]))
    shape, unit = rng.choice([0.5, 0.8, 1.5]), rng.choice([0.01, 1, 100])
    x = np.round(10 * rng.weibull(shape, n) + 0.05, 2) * unit
    c = rng.choice([1, -1], n)
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = sp.Gompertz.fit(x, c)
    assert model.neg_ll() < 103.7596333


@pytest.mark.parametrize("extra", [{"lfp": True}, {"zi": True}])
@pytest.mark.parametrize("seed", range(6))
def test_with_a_share_of_zeros_or_of_units_that_never_fail(extra, seed):
    # The second search is of a plain fit: with a start for the shape and the
    # rate alone, one with a share stopped with an error of zip's.
    rng = np.random.default_rng([5, seed])
    x = np.round(10 * rng.weibull(0.5, 60) + 0.05, 2)
    c = rng.choice([1, -1], 60)
    if "zi" in extra:
        x, c = np.r_[x, np.zeros(5)], np.r_[c, np.zeros(5, dtype=int)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = sp.Gompertz.fit(x[:60], c[:60])
        model = sp.Gompertz.fit(x, c, **extra)
    assert np.all(np.isfinite(model.params))
    if "lfp" in extra:
        # (the plain law is one with a share of 1)
        assert model.neg_ll() < plain.neg_ll() + 1e-2


HOW = {
    "lfp and zi": {"lfp": True, "zi": True},
    "rate held": {"fixed": {"rate": 0.1}},
    "shape held": {"fixed": {"shape": -0.2}},
    "shape held, lfp": {"fixed": {"shape": -0.2}, "lfp": True},
    "share held": {"fixed": {"lfp_p": 0.8}, "lfp": True},
    "zeros held": {"fixed": {"f0": 0.1}, "zi": True},
    "offset": {"offset": True},
    "weights": {"w": np.linspace(0.5, 2.0, 40)},
    "counts": {"n": np.tile([1, 2], 20)},
    "init": {"init": [-0.1, 0.1]},
}


@pytest.mark.parametrize("name", HOW)
def test_no_way_of_fitting_ends_in_a_bare_error(name):
    # A model, or a refusal that says why
    how, models = HOW[name], 0
    for seed in range(3):
        rng = np.random.default_rng([6, seed])
        x = np.round(10 * rng.weibull(0.4, 40) + 0.05, 2)
        c = rng.choice([1, -1], 40)
        if "zi" in how:
            x[:4], c[:4] = 0.0, 0
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = sp.Gompertz.fit(x, c, **how)
            except NoFiniteMaximumError as refusal:
                assert "No finite maximum" in str(refusal)
                continue
        models += 1
        assert np.isfinite(model.neg_ll())
        for key, value in how.get("fixed", {}).items():
            if key in sp.Gompertz.param_map:
                got = model.params[sp.Gompertz.param_map[key]]
            else:
                got = getattr(model, key)
            assert got == pytest.approx(value)
    assert models or name == "offset"


def test_a_run_off_with_units_that_never_fail_is_refused():
    # The likelihood rises to a level as the shape grows. A second search went
    # farther out on it, for 3e-6 more, and the fit said nothing. It is proven
    # to have no maximum: one age explains every row.
    x = [0.32, 19.3, 15.1, 19.55, 13.65, 18.53, 2.28, 8.39, 16.65, 12.81]
    with pytest.raises(NoFiniteMaximumError, match="a single failure time"):
        sp.Gompertz.fit(x, [1] + [-1] * 9, lfp=True)
