"""``xl`` and ``xr`` given to a fit whose ranges are pairs in ``x``: the
same thing spelt twice (#1602, item 9). That every registered fit takes
both or neither is checked in ``conformance/test_data_forms.py``."""

import inspect

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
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
    # The frame's columns, which this fit_from_df does not read
    frame = pd.DataFrame(dict(z=[0.0, 1] * 3, a=LOW, b=HIGH))
    with pytest.raises(ValueError, match="IntervalCoxPH take ranges xl"):
        sp.BuckleyJames.fit_from_df(
            frame, x_col=None, Z_cols=["z"], xl_col="a", xr_col="b"
        )


def test_the_signature_shows_them():
    for fit in (sp.WeibullPH.fit, sp.CoxPH.fit_bayes, rc.HPP.fit):
        assert {"xl", "xr"} <= set(inspect.signature(fit).parameters)
