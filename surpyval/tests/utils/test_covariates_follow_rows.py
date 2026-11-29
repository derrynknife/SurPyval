"""Covariates and ids given after construction follow their rows.

``SurpyvalData(x)`` groups tied rows and sorts them; ``add_covariates(Z)``
used to attach ``Z`` in the caller's order to the sorted rows, pairing
each row with another row's covariates, and fits were silently wrong
(WeibullPH's coefficient -0.049 on data simulated at 0.8 and fitted at
1.531 from the arrays). The constructor now records how the rows were
given, and anything given one per row afterwards (``add_covariates``,
``ids`` or ``i``, or ``Z``, ``strata`` and the like beside the data in a
fit) puts them back in that order first. Where the order is not known
(rows taken from, or combined with, reordered data, or read back from a
dict of it) it is refused, naming the fix.
"""

import pickle

import numpy as np
import pytest

import surpyval as sp
from surpyval import SurpyvalData

NOT_KNOWN = "original order is not known"


def _repro():
    rng = np.random.default_rng(0)
    z = rng.normal(size=60)
    x = rng.weibull(2, 60) * np.exp(-0.8 * z)
    return x, z.reshape(-1, 1)


def _mixed():
    """Unsorted rows with ties (some tied in every field), right, left
    and observed rows, and left and right truncation."""
    x = np.array([4.0, 2, 4, 7, 2, 9, 4, 1, 6, 2, 8, 5, 3, 7, 4, 6])
    c = np.array([0, 1, 0, 0, 1, 1, 0, -1, 0, 0, 1, 0, 0, 0, 0, 1])
    tl = np.array([0, 0, 0, 0.5, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0.5, 0, 0])
    tr = np.array([np.inf] * 12 + [10, np.inf, np.inf, np.inf])
    Z = np.column_stack(
        [
            [0.3, -1.2, 0.8, 0.1, 0.9, -0.4, -0.7, 1.5, 0.2, 0.6, -0.9, 1.1]
            + [-0.3, 0.4, 0.0, 0.7],
            [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 0],
        ]
    ).astype(float)
    return x, c, tl, tr, Z


def test_the_repro_fits_as_the_arrays_do():
    x, Z = _repro()
    data = SurpyvalData(x=x)
    data.add_covariates(Z)
    # Before: beta -0.049, against 1.531 from the arrays
    np.testing.assert_array_equal(
        sp.WeibullPH.fit(data).params, sp.WeibullPH.fit(x, Z=Z).params
    )
    assert data == SurpyvalData(x=x, Z=Z)


def test_ties_censoring_and_truncation_follow_their_rows():
    x, c, tl, tr, Z = _mixed()
    data = SurpyvalData(x, c, tl=tl, tr=tr)
    assert len(data.x) < len(x)  # tied rows were merged
    data.add_covariates(Z)
    assert data == SurpyvalData(x, c, tl=tl, tr=tr, Z=Z)
    arrays = sp.WeibullPH.fit(x, c=c, tl=tl, tr=tr, Z=Z)
    np.testing.assert_array_equal(sp.WeibullPH.fit(data).params, arrays.params)
    np.testing.assert_array_equal(
        sp.CoxPH.fit(data).params,
        sp.CoxPH.fit(x, c=c, tl=tl, tr=tr, Z=Z).params,
    )


def test_a_permutation_of_the_rows_gives_the_same_fit():
    x, c, tl, tr, Z = _mixed()
    order = np.random.default_rng(3).permutation(len(x))
    data = SurpyvalData(x[order], c[order], tl=tl[order], tr=tr[order])
    data.add_covariates(Z[order])
    reference = sp.WeibullPH.fit(x, c=c, tl=tl, tr=tr, Z=Z)
    # The regression fits put the rows in one order of their own (#746)
    np.testing.assert_array_equal(
        sp.WeibullPH.fit(data).params, reference.params
    )


def test_interval_censored_rows_follow_too():
    x = [[1.0, 2.0], 3.0, [1.0, 2.0], [0.5, 4.0], 3.0, 2.5, [1.0, 2.0]]
    c = [2, 0, 2, 2, 0, 1, 2]
    Z = np.array([[0.1], [0.5], [-0.2], [0.9], [0.3], [-0.6], [0.4]])
    data = SurpyvalData(x, c)
    data.add_covariates(Z)
    assert data == SurpyvalData(x, c, Z=Z)


def test_weighted_rows_follow_too():
    x, c, tl, tr, Z = _mixed()
    w = np.where(np.arange(len(x)) % 3 == 0, 2.0, 1.0)
    data = SurpyvalData(x, c, tl=tl, tr=tr, w=w)
    data.add_covariates(Z)
    assert data == SurpyvalData(x, c, tl=tl, tr=tr, w=w, Z=Z)


def test_covariates_beside_the_data_in_a_fit_follow_their_rows():
    x, c, tl, tr, Z = _mixed()
    data = SurpyvalData(x, c, tl=tl, tr=tr)
    before = data.x.copy()
    np.testing.assert_array_equal(
        sp.WeibullPH.fit(data, Z=Z).params,
        sp.WeibullPH.fit(x, c=c, tl=tl, tr=tr, Z=Z).params,
    )
    # The caller's data is left as it was
    np.testing.assert_array_equal(data.x, before)
    assert data.Z is None


def test_strata_beside_the_data_follow_their_rows():
    x, c, _, _, Z = _mixed()
    c = np.abs(c)  # the stratified partial likelihood: exact and right
    strata = np.array([0, 1] * 8)
    data = SurpyvalData(x, c)
    np.testing.assert_array_equal(
        sp.CoxPH.fit(data, Z=Z, strata=strata).params,
        sp.CoxPH.fit(x, c=c, Z=Z, strata=strata).params,
    )


def test_ids_set_afterwards_follow_their_rows():
    x = np.array([5.0, 1, 3, 1])
    ids = ["a", "b", "c", "d"]
    data = SurpyvalData(x)
    data.i = ids
    assert data == SurpyvalData(x, i=ids)
    data = SurpyvalData(x)
    data.ids = ids
    assert data == SurpyvalData(x, ids=ids)


def test_covariates_for_the_grouped_rows_are_refused():
    x, c, tl, tr, Z = _mixed()
    data = SurpyvalData(x, c, tl=tl, tr=tr)
    with pytest.raises(ValueError, match="given as 16 rows") as info:
        data.add_covariates(Z[: len(data.x)])
    assert "one row of covariates per value" in str(info.value)


@pytest.mark.parametrize(
    "make",
    [
        lambda: SurpyvalData([3.0, 1, 2, 5])[[0, 1, 2]],
        lambda: SurpyvalData([3.0, 1, 2]) + SurpyvalData([6.0, 4]),
        lambda: SurpyvalData.from_dict(SurpyvalData([3.0, 1, 2]).to_dict()),
        lambda: SurpyvalData([3.0, 1, 2]).resample(random_state=1, size=3),
    ],
    ids=["indexed", "concat", "from_dict", "resample"],
)
def test_an_order_that_is_not_known_is_refused(make):
    data = make()
    with pytest.raises(ValueError, match=NOT_KNOWN) as info:
        data.add_covariates(np.ones((len(data.x), 1)))
    assert "SurpyvalData(x, c, n, t, Z=...)" in str(info.value)
    with pytest.raises(ValueError, match=NOT_KNOWN):
        data.i = list(range(len(data.x)))
    with pytest.raises(ValueError, match=f"{NOT_KNOWN}.*'strata'"):
        sp.CoxPH.fit(data, strata=np.zeros(len(data.x)))


@pytest.mark.parametrize(
    "make",
    [
        lambda: SurpyvalData([1.0, 2, 3, 5])[[0, 1, 2]],
        lambda: SurpyvalData([1.0, 2]) + SurpyvalData([4.0, 6]),
        lambda: SurpyvalData.from_dict(SurpyvalData([1.0, 2, 3]).to_dict()),
    ],
    ids=["indexed", "concat", "from_dict"],
)
def test_rows_never_reordered_take_covariates_in_their_order(make):
    data = make()
    Z = np.arange(len(data.x), dtype=float).reshape(-1, 1)
    data.add_covariates(Z)
    np.testing.assert_array_equal(data.Z, Z)


def test_how_the_rows_were_given_survives_a_pickle_and_a_new_clock():
    x, c, tl, tr, Z = _mixed()
    data = pickle.loads(pickle.dumps(SurpyvalData(x, c, tl=tl, tr=tr)))
    data.add_covariates(Z)
    assert data == SurpyvalData(x, c, tl=tl, tr=tr, Z=Z)
    data = SurpyvalData(x, c, tl=tl, tr=tr).rescale_time(2.0)
    data.add_covariates(Z)
    assert data == SurpyvalData(x / 2, c, tl=tl / 2, tr=tr / 2, Z=Z)
