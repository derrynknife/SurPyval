"""
Tests Standby Nodes.

Uses pytest fixtures located in conftest.py in the tests/ directory.
"""

import numpy as np
import pytest

import surpyval as surv
from surpyval import Uniform


def test_impermitted_truncation():
    x = Uniform.random(100, 0, 10)
    x = np.sort(x)
    tr = np.ones_like(x) * np.inf
    tr[-1] = 100
    # Truncation beyond the data does not change the exact-data MLE (it
    # used to be refused whenever the largest value was truncated).
    assert (
        pytest.approx(np.array([x.min(), x.max()]))
        == Uniform.fit(x, tr=tr).params
    )

    tr = np.ones_like(x) * np.inf
    tr[-2] = 100
    assert (
        pytest.approx(np.array([x.min(), x.max()]))
        == Uniform.fit(x, tr=tr).params
    )

    x = Uniform.random(100, 0, 10)
    x = np.sort(x)
    tl = np.ones_like(x) * np.inf
    tl[0] = -1
    # Every other value sits below its left truncation point: invalid data
    with pytest.raises(ValueError):
        Uniform.fit(x, tl=tl)


def test_fitted_support_is_data_dependent():
    # A fitted uniform's support is its [a, b] interval, not the whole real
    # line. The distribution declares NaN support and resolves it from the
    # fitted a/b parameters (support_param_index defaults to (0, 1)).
    assert np.all(np.isnan(Uniform.support))

    x = Uniform.random(1_000, 2.0, 7.0)
    model = Uniform.fit(x)
    assert pytest.approx(model.params) == np.array(model.support)
    assert np.isfinite(model.support).all()


def test_from_params_support_matches_params():
    model = Uniform.from_params([3.0, 9.0])
    assert np.array_equal(model.support, [3.0, 9.0])


def test_a_censored_unit_anywhere_is_fitted():
    # (refused before #2524: at the extremes or not)
    x = np.sort(Uniform.random(100, 0, 10))
    for idx, flag in ((-1, 1), (-2, 1), (0, -1), (50, 1)):
        c = np.zeros_like(x)
        c[idx] = flag
        model = Uniform.fit(x, c=c)
        assert model.maximum == "verified"
        assert model.a <= x[c == 0].min() and x[c == 0].max() <= model.b
    # every law between 2 and 5 is certain of these rows
    with pytest.raises(ValueError, match="no single best answer"):
        Uniform.fit([2.0, 5.0, 6.0], c=[1, -1, -1])


# ---------------------------------------------------------------------------
# The Uniform MLE with censoring.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "x, c, ends",
    [
        # 3 log(b - 9.9) - 5 log(b): right, below the max
        ([0, 9.9, 9.9, 9.9, 10], [0, 1, 1, 1, 0], [0, 24.75]),
        # log(b - 10) - 4 log(b): right, tied with the max
        ([0, 10, 10, 5], [0, 0, 1, 0], [0, 40 / 3]),
        # left
        ([-10, -10, -5, 0], [0, -1, 0, 0], [-40 / 3, 0]),
        # log(b - 5) - 4 log(b - 1): right, at the max
        ([1.0, 2, 3, 5], [0, 0, 0, 1], [1, 19 / 3]),
    ],
)
def test_uniform_mle_of_censored_data(x, c, ends):
    # Refused before #2524. The estimates sit on a wall of the likelihood,
    # where the covariance was not positive definite and the Wald bounds were
    # nan or several times too wide (#460): there is none.
    model = surv.Uniform.fit(x, c=c)
    np.testing.assert_allclose(model.params, ends, rtol=1e-12)
    assert model.maximum == "verified"
    with pytest.raises(ValueError, match="only the estimates are known"):
        model.cb([5.0])


def test_uniform_other_methods_take_censored_data():
    x, c = [0, 2, 4, 6, 9.9, 9.9, 10], [0, 0, 0, 0, 1, 1, 0]
    model = surv.Uniform.fit(x, c=c, how="MPS")
    assert model.params[0] <= 0 and model.params[1] >= 10


def test_uniform_complete_data_still_closed_form():
    x = np.array([2.0, 3.5, 7.0, 4.2])
    model = surv.Uniform.fit(x)
    np.testing.assert_array_equal(model.params, [2.0, 7.0])


def test_uniform_reports_its_closed_form_as_the_optimizer():
    assert surv.Uniform.fit([1.0, 2.0, 3.0, 5.0]).optimizer == "closed-form"


# ---------------------------------------------------------------------------
# The Uniform MLE with truncation.
# ---------------------------------------------------------------------------


def test_uniform_accepts_truncation_beyond_the_data():
    model = surv.Uniform.fit([1.0, 2, 3, 4], tr=100)
    assert np.allclose(model.params, [1, 4])


def test_uniform_takes_censored_data_in_a_window():
    # (refused before #2524; a window that ends beyond b changes nothing)
    model = surv.Uniform.fit([1.0, 2, 3, 5], [0, 0, 0, 1], tr=100)
    np.testing.assert_allclose(model.params, [1, 19 / 3], rtol=1e-12)


@pytest.mark.parametrize("name", ["Uniform", "Beta4"])
def test_issue_1602_infinite_exact_time_is_refused_naming_x(name):
    # A support whose ends are the data's own caught nothing: the Uniform
    # ended "fit produced non-finite parameters" and the Beta4 with an
    # IndexError from its covariance.
    import surpyval as sp

    with pytest.raises(ValueError, match="must be finite in 'x'"):
        getattr(sp, name).fit([1.0, 2.0, 3.0, 4.0, np.inf, 2.5, 3.5])
