"""``xl`` and ``xr`` given to a fit whose ranges are pairs in ``x``: the
same thing spelt twice (#1602, item 9). That every registered fit takes
both or neither is checked in ``conformance/test_data_forms.py``."""

import inspect

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
import surpyval.multistate as ms
import surpyval.recurrent as rc

LOW = [1.0, 2, 3, 4, 5, 6]
HIGH = [2.0, 2, 5, 4, np.inf, 9]
Z = [[0.0], [1.0]] * 3
PAIRS = np.column_stack([LOW, HIGH])


@pytest.mark.parametrize("options", [{}, {"penalizer": 0.1}])
def test_the_ends_are_the_pair(options):
    # An exact time (2, 2), a right-censored one (5, inf), and intervals
    pairs = sp.WeibullPH.fit(PAIRS, Z, **options).params
    ends = sp.WeibullPH.fit(Z=Z, xl=LOW, xr=HIGH, **options).params
    np.testing.assert_array_equal(ends, pairs)
    flagged = sp.WeibullPH.fit(
        Z=Z, xl=LOW, xr=HIGH, c=[2, 0, 2, 0, 2, 2], **options
    )
    np.testing.assert_allclose(flagged.params, pairs, rtol=1e-6)


def test_the_covariates_of_a_frame_keep_their_names():
    # (the names are read by a decorator above the one that reads xl)
    frame = pd.DataFrame(Z, columns=["hot"])
    model = sp.WeibullPH.fit(Z=frame, xl=pd.Series(LOW), xr=pd.Series(HIGH))
    assert model.feature_names == ["hot"]


def test_a_time_or_a_range_on_each_row():
    x = [None, 2, None, 4, None, None]
    xl, xr = [1, None, 3, None, 5, 6], [2, None, 5, None, np.inf, 9]
    pairs = sp.WeibullPH.fit(PAIRS, Z).params
    mixed = sp.WeibullPH.fit(x, Z, xl=xl, xr=xr).params
    np.testing.assert_allclose(mixed, pairs, rtol=1e-6)
    # Which of the two holds is not known; its other columns are the row's
    x[0] = 1.5
    with pytest.raises(ValueError, match="Row 0 has both an exact time"):
        sp.WeibullPH.fit(x, Z, xl=xl, xr=xr)


def test_counts_in_intervals():
    counts = dict(i=[1, 1, 1, 2, 2, 2], c=[2] * 6, n=[3, 2, 1, 4, 2, 2])
    xl, xr = [0.0, 10, 20] * 2, [10.0, 20, 30] * 2
    ends = rc.CrowAMSAA.fit(xl=xl, xr=xr, **counts)
    pairs = rc.CrowAMSAA.fit(np.column_stack([xl, xr]), **counts)
    np.testing.assert_array_equal(ends.params, pairs.params)


def test_the_ends_as_columns():
    # Fits whose fit_from_df had no column for an interval
    frame = pd.DataFrame(
        dict(i=[1] * 3 + [2] * 3, c=2, n=[3, 2, 1, 4, 2, 2])
        | dict(a=[0.0, 10, 20] * 2, b=[10.0, 20, 30] * 2)
    )
    names = dict(i_col="i", c_col="c", n_col="n", xl_col="a", xr_col="b")
    arrays = rc.CrowAMSAA.fit(
        xl=frame.a, xr=frame.b, i=frame.i, c=frame.c, n=frame.n
    )
    got = rc.CrowAMSAA.fit_from_df(frame, **names)
    np.testing.assert_array_equal(got.params, arrays.params)
    with pytest.raises(ValueError, match="xr_col='z' is not a column"):
        rc.CrowAMSAA.fit_from_df(frame, **dict(names, xr_col="z"))
    with pytest.raises(ValueError, match="name the columns of both"):
        rc.CrowAMSAA.fit_from_df(frame, i_col="i", xl_col="a")
    # A time or a range on each row
    moves = pd.DataFrame(
        dict(x=[None, 2, None, 4, None, None], a=[1, None, 3, None, 5, 6])
        | dict(b=[2, None, 5, None, 8, 9], e="dead", s="well")
    )
    mixed = ms.ParametricMultiState.fit_from_df(
        moves, "x", "e", "s", xl_col="a", xr_col="b"
    )
    pairs = np.column_stack([LOW, [2, 2, 5, 4, 8, 9]])
    want = ms.ParametricMultiState.fit(pairs, ["dead"] * 6, ["well"] * 6)
    np.testing.assert_allclose(mixed.params, want.params, rtol=1e-6)


def test_what_is_refused():
    data = sp.SurpyvalData(xl=LOW, xr=HIGH, Z=Z)
    with pytest.raises(TypeError, match="leave out 'xl' and 'xr'"):
        sp.WeibullPH.fit(data, xl=LOW, xr=HIGH)
    with pytest.raises(ValueError, match="both 'xl"):
        sp.WeibullPH.fit(Z=Z, xl=LOW)
    # A fit of no intervals, as it refuses the pair
    messages = []
    for given in (dict(x=PAIRS), dict(xl=LOW, xr=HIGH)):
        with pytest.raises(ValueError, match="IntervalCoxPH") as refused:
            sp.BuckleyJames.fit(Z=Z, **given)
        messages.append(str(refused.value))
    assert messages[0] == messages[1]
    # ... and from the columns of a frame
    frame = pd.DataFrame(dict(z=[0.0, 1] * 3, a=LOW, b=HIGH))
    with pytest.raises(ValueError, match="IntervalCoxPH"):
        sp.BuckleyJames.fit_from_df(
            frame, Z_cols=["z"], xl_col="a", xr_col="b"
        )


def test_the_signature_shows_them():
    for fit in (sp.WeibullPH.fit, sp.CoxPH.fit_bayes, rc.HPP.fit):
        assert {"xl", "xr"} <= set(inspect.signature(fit).parameters)
    names = set(inspect.signature(rc.HPP.fit_from_df).parameters)
    assert {"xl_col", "xr_col"} <= names
