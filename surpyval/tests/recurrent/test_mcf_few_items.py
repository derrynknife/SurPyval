"""MCFs, and the comparison of two, whose items are few or do not differ:
the robust variance is told from how they differ, so a variance of 0 is no
exact answer, and one from a few items is too small."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import chi2, ttest_ind

from surpyval.recurrent import (
    MCFDiffResult,
    NonParametricCounting,
    TerminalMCF,
    mcf_diff,
)

EQUAL = [(2, 4, 6), (3, 5, 7), (2.5, 4.5, 8)]
ONCE = [(2,), (3,), (5,)]
KINDS = pytest.mark.parametrize("terminal", [False, True])


def group(times, terminal=False, end=10.0):
    """Items watched to ``end`` with events at ``times``, one entry each."""
    x, i, c = [], [], []
    for k, own in enumerate(times):
        x += [*own, end]
        i += [k] * (len(own) + 1)
        c += [0] * len(own) + [1]
    if terminal:
        ends = dict.fromkeys(range(len(times)), 0)
        return TerminalMCF.fit(x, i=i, c=c, terminal=ends)
    return NonParametricCounting.fit(x, i=i, c=c)


@KINDS
@pytest.mark.parametrize("times", [EQUAL, ONCE], ids=["three", "one"])
def test_no_spread_is_no_exact_difference(times, terminal):
    a, b = group(times, terminal), group([()] * 3, terminal)
    with pytest.warns(UserWarning, match="no answer with the constant") as w:
        result = mcf_diff(a, b, method="chi2")
    said = str(w[0].message)
    assert f"3 items and {3 * len(times[0])} events in group a" in said
    assert "linear weight is too small" in said
    assert ("test_variance='poisson'" in said) != terminal
    assert np.isnan(result.p_value) and np.isnan(result.statistic)
    assert result.tests["constant"]["score_var"] == 0
    with pytest.warns(UserWarning, match="bounds are nan at 1 time"):
        bounds = result.diff_cb([1, 2, 9])
    assert np.all(bounds[0] == 0) and np.all(np.isfinite(bounds[1]))
    assert np.all(np.isnan(bounds[2])) and np.isnan(result.se[-1])
    assert result.diff(9) == len(times[0])
    # The same after saving, bounds and warning included
    again = MCFDiffResult.from_dict(result.to_dict())
    with pytest.warns(UserWarning, match="bounds are nan at 1 time"):
        assert np.isnan(again.diff_cb(9)).all()
    # The permutation test (the default) has no answer either, and says so
    with pytest.warns(UserWarning, match="no answer with the constant"):
        default = mcf_diff(a, b)
    assert np.isnan(default.p_value)


def test_the_poisson_variance_answers():
    """Three events in each of 3 items against none in 3: with all under
    observation throughout, the score is 3/2 of the difference of 3 and its
    variance (3/2)**2 times 3 steps of 1/3 a unit, over 3."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = mcf_diff(
            group(EQUAL), group([()] * 3), test_variance="poisson"
        )
    assert_allclose(result.statistic, 9.0, rtol=1e-12)
    assert_allclose(result.p_value, chi2.sf(9.0, 1), rtol=1e-12)


@KINDS
def test_too_few_items_and_a_group_without_events(terminal):
    varied = [(2, 4), (3,), (1, 5, 6), (), (7,)] * 3
    big, few = group(varied, terminal), group(varied[:4], terminal)
    empty = group([()] * 15, terminal)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        mcf_diff(big, big).diff_cb([3, 9])
    with pytest.warns(UserWarning, match="15 items in group a and 4 in"):
        result = mcf_diff(big, few, method="chi2")
    with pytest.warns(UserWarning, match="15 items in group a and 4 in"):
        result.diff_cb(9, variance="robust")
    # the default bounds (jackknife, t) allow for the few items; those of
    # two TerminalMCFs have the robust variance alone, and say so
    if terminal:
        with pytest.warns(UserWarning, match="15 items in group a and 4 in"):
            result.diff_cb(9)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            result.diff_cb(9)
    with pytest.warns(UserWarning, match="group b has no events in its 15"):
        result = mcf_diff(big, empty, method="chi2")
    assert result.p_value < 0.05
    with pytest.warns(UserWarning, match="group b has no events in its 15"):
        result.diff_cb(9)
    with pytest.warns(UserWarning, match="15 item.* group b do not differ"):
        mcf_diff(
            big,
            group([(k / 2,) for k in range(1, 16)], terminal),
            method="chi2",
        )


def test_a_score_of_zero_needs_no_variance():
    a, b = group([(2,)] * 12), group([(2,)] * 12)
    result = mcf_diff(a, b)
    assert result.p_value == 1.0 and result.statistic == 0.0
    # ... but its interval does
    with pytest.warns(UserWarning, match="bounds are nan"):
        assert np.isnan(result.diff_cb(9)).all()


def test_it_is_welchs_test_of_the_counts_but_for_the_correction():
    """Items all watched for the same time: the chi-squared statistic is
    Welch's with each group's variance over ``n`` in place of ``n - 1``;
    the jackknife variance of the permutation and t references makes that
    correction, so theirs is Welch's."""
    rng = np.random.default_rng(51)
    counts = [rng.poisson(3.0, 12), rng.poisson(4.0, 12)]
    a, b = (
        group([np.sort(rng.uniform(0, 10, n)) for n in own]) for own in counts
    )
    welch = ttest_ind(*counts, equal_var=False).statistic
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chi = mcf_diff(a, b, method="chi2").statistic
    assert_allclose(chi, welch**2 * 12 / 11, rtol=1e-10)
    for method in ("t", "permutation"):
        got = mcf_diff(a, b, method=method, random_state=1).statistic
        assert_allclose(got, welch**2, rtol=1e-10)


@KINDS
@pytest.mark.parametrize("method", ["wald", "bootstrap"])
@pytest.mark.parametrize("interp", ["step", "linear"])
def test_one_groups_own_bounds(terminal, method, interp):
    model = group(EQUAL, terminal)
    with pytest.warns(UserWarning, match="nan at 1 of the 3 time") as said:
        bounds = model.mcf_cb(
            [1, 4, 9], interp=interp, method=method, random_state=1
        )
    assert any("HPP or CrowAMSAA" in str(w.message) for w in said)
    assert np.all(np.isfinite(bounds[:2])) and np.all(np.isnan(bounds[2]))
    one = group([(2, 4)], terminal)
    with pytest.warns(UserWarning, match="as a single item always has"):
        upper = one.mcf_cb([1, 5], "upper", interp="step", method=method)
    assert upper[0] == 0 and np.isnan(upper[1])


def test_rounding_is_told_from_a_small_spread():
    """300 items of 40 events each, at their own times: no spread, though
    the sums are not exact. One event more in one item is a spread."""
    rng = np.random.default_rng(52)
    times = [np.sort(rng.uniform(0, 9, 40)) for _ in range(300)]
    with pytest.warns(UserWarning, match="bounds of the MCF are nan"):
        assert np.isnan(group(times).mcf_cb(9.5)).all()
    times[0] = np.append(times[0], 9.2)
    model = group(times)
    # (mean of squares less the square of the mean, over n)
    assert_allclose(model.var[-1], (299 / 300**2) / 300, rtol=1e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.all(np.isfinite(model.mcf_cb(9.5)))


@KINDS
def test_a_plot_leaves_unknown_bounds_out(terminal):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for times in ([(2, 4)], EQUAL):
            fig, ax = plt.subplots()
            group(times, terminal).plot(ax=ax)
            labels.append(ax.get_legend_handles_labels()[1])
            plt.close(fig)
    assert not any("bounds" in label for label in labels[0])
    assert any("bounds" in label for label in labels[1])
