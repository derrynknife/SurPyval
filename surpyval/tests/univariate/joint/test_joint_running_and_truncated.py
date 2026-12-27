"""An item still running at ``x`` that is in the data only because it failed
by ``tr`` failed between the two: the same item as ``c=2`` on ``[x, tr]``.
It was read as one that outlived ``x``, over the chance of failing by
``tr``, which has no upper limit as the scale grows (#2442)."""

import warnings

import numpy as np
import pytest

from surpyval import (
    JointPH,
    SurpyvalData,
    Weibull,
    WeibullJointAFT,
    WeibullJointPH,
)
from surpyval.degradation import LinearPath
from surpyval.univariate.joint import joint_ph

N = 30


def items():
    """30 items, every third one running at ``x`` and truncated at 1.6 of
    that, and the same as intervals; two readings of a marker each."""
    g = np.random.default_rng(1)
    x = np.round(8 * g.weibull(1.8, N) + 1.5, 1)
    c = np.zeros(N, dtype=int)
    c[::3] = 1
    tr = np.where(c == 1, np.round(1.6 * x, 1), np.inf)
    markers = [
        {0.0: 2 + 0.3 * g.normal(), 1.0: 2 + 0.3 * g.normal()}
        for _ in range(N)
    ]
    running = dict(x=x, c=c, tr=tr)
    between = dict(
        x=np.column_stack([x, np.where(c == 1, tr, x)]),
        c=np.where(c == 1, 2, 0),
        tr=tr,
    )
    return running, between, markers


def fitted(fitter, **keywords):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(**keywords)


def same(one, two):
    a, b = one._fit_data.arrays, two._fit_data.arrays
    for name in ("T", "d", "U", "L", "Rt", "e"):
        np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
    np.testing.assert_allclose(
        np.ravel(one.params), np.ravel(two.params), rtol=1e-9
    )
    grid = np.array([3.0, 8.0, 15.0])
    np.testing.assert_allclose(one.sf(grid), two.sf(grid), rtol=1e-9)


@pytest.mark.parametrize("fitter", [WeibullJointPH, WeibullJointAFT])
def test_a_two_stage_fit_reads_the_interval(fitter):
    running, between, markers = items()
    one, two = (
        fitted(fitter, markers=markers, how="two-stage", **data)
        for data in (running, between)
    )
    same(one, two)
    # the lifetimes' scale, by themselves 12.93; it was 16.3
    assert float(one.sf(12.93)) == pytest.approx(np.exp(-1), abs=0.03)


def test_the_joint_likelihood_is_the_intervals():
    """By hand, the numbers of the same items as intervals; it was 57.68
    with a scale of 16.5."""
    running, _, markers = items()
    model = fitted(WeibullJointPH, markers=markers, **running)
    assert model.neg_ll() == pytest.approx(68.1827, abs=1e-3)
    assert model.params[-3:] == pytest.approx([12.711, 2.393, 0.202], abs=0.01)


def test_several_failure_modes_read_the_interval():
    """Which mode it will fail by is not known, as of an interval without
    one in ``e``."""
    running, between, markers = items()
    e = np.where(np.arange(N) % 3 == 1, "wear", "shock").astype(object)
    e[::3] = None
    read = [
        joint_ph._records(
            data["x"], data["c"], None, None, None, data["tr"], None, markers
        )[:2]
        for data in (running, between)
    ]
    one, two = (joint_ph._lifetimes(records) for records, _ in read)
    for a, b in zip(one, two):
        np.testing.assert_array_equal(a, b)
    modes = [joint_ph._causes(e, *given) for given in read]
    assert modes[0][0] == modes[1][0]
    np.testing.assert_array_equal(modes[0][1], modes[1][1])
    assert (modes[0][1][::3] == -1).all()


def test_several_markers():
    running, between, markers = items()
    g = np.random.default_rng(2)
    both = [
        {"heat": m, "wear": {t: 1 + 0.2 * g.normal() for t in m}}
        for m in markers
    ]
    fitter = JointPH(Weibull, {"heat": LinearPath, "wear": LinearPath})
    one, two = (
        fitted(fitter, markers=both, how="two-stage", **data)
        for data in (running, between)
    )
    same(one, two)


def test_the_data_stay_as_they_were_given():
    running, _, markers = items()
    data = SurpyvalData(**running, group_and_sort=False)
    before = [np.array(data.c), np.array(data.x), np.array(data.t)]
    model = fitted(WeibullJointPH, x=data, markers=markers, how="two-stage")
    for was, now in zip(before, (data.c, data.x, data.t)):
        np.testing.assert_array_equal(was, now)
    records = model._fit_data.records
    assert [r.outcome for r in records[:3]] == [
        "right_censored",
        "observed",
        "observed",
    ]


def test_an_item_still_running_without_a_truncation_is_as_it_was():
    running, _, markers = items()
    running["tr"] = np.full(N, np.inf)
    model = fitted(WeibullJointPH, markers=markers, how="two-stage", **running)
    assert not np.isfinite(model._fit_data.arrays.U).any()
    # nor is one that failed at a known age, with a truncation
    running["c"] = np.zeros(N, dtype=int)
    running["tr"] = 2 * running["x"]
    model = fitted(WeibullJointPH, markers=markers, how="two-stage", **running)
    assert not np.isfinite(model._fit_data.arrays.U).any()
    assert np.isfinite(model._fit_data.arrays.Rt).all()
