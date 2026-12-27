"""A bootstrap refit whose stress coefficient alone ran off is read at its
limit, not where its search stopped (which differs by processor)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.degradation._bounds import _at_its_limit, _only_way_off
from surpyval.utils.no_maximum import fit_anyway

X = np.array([4.0, 5.5, 7.0, 8.0, 10.0, 6.0, 6.0, 6.0, 6.0])
C = np.array([0] * 5 + [1] * 4)
#: Five units failed at a stress of 0, and four at 1 did not.
GROUP = np.repeat([0.0, 1.0], [5, 4])
MODELS = {
    "aft": sp.AFT(sp.Weibull),
    "aft lognormal": sp.AFT(sp.LogNormal),
    "ph": sp.PH(sp.Weibull),
    "po": sp.PO(sp.LogLogistic),
}


def _life(fitter, Z, c=C, **how):
    with fit_anyway(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fitter.fit(X, Z=Z, c=c, **how)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@pytest.mark.parametrize("name", MODELS)
def test_each_side_goes_to_its_own_limit(name, sign):
    life = _life(MODELS[name], sign * GROUP[:, None])
    assert list(life._runaway) == [2]
    Z = sign * np.array([[0.0], [1.0], [0.01], [-1.0], [np.nan]])
    x = np.full(len(Z), 6.0)
    rows = _at_its_limit(life, Z)
    sf = life.sf(x, rows)
    # At a stress of 0 to the last bit; where none failed all outlive any
    # time, and on the other side none does
    assert rows[0, 0] == 0.0 and sf[0] == life.sf(x, Z)[0]
    np.testing.assert_array_equal(sf[1:3], 1.0)
    assert 0.0 <= sf[3] < 1e-200 and np.isnan(sf[4])
    assert Z[1, 0] == sign  # (the caller's own is not written on)


def test_another_covariate_keeps_its_effect():
    # Where the stress is 0 the other one's curve is the fit's, and the row
    # is given as one of the rows' own values, or as a scalar.
    other = np.array([1.0, 0, 1, 1, 0, 1, 0, 1, 0])
    life = _life(MODELS["aft"], np.column_stack([GROUP, other]))
    assert list(life._runaway) == [2]
    np.testing.assert_array_equal(_at_its_limit(life, [0.0, 1.0]), [[0, 1]])
    assert life.sf([9.0], _at_its_limit(life, [1.0, 1.0]))[0] == 1.0
    one = _life(MODELS["aft"], GROUP[:, None])
    assert one.sf([9.0], _at_its_limit(one, 1.0))[0] == 1.0


@pytest.mark.parametrize("name", MODELS)
def test_any_other_refit_is_read_as_it_is(name):
    both = np.column_stack([GROUP, np.r_[np.zeros(5), 2.0, 1, 2, 1]])
    found = C.copy()
    found[-1] = 0
    fits = [
        # One with a maximum
        _life(MODELS[name], GROUP[:, None], c=found),
        # The baseline at a stress of 0 goes with the coefficient, whether
        # that is where the user has it or the mean
        _life(MODELS[name], 1.0 + GROUP[:, None]),
        _life(MODELS[name], GROUP[:, None], center=True),
        # Two coefficients
        _life(MODELS[name], both),
    ]
    assert fits[0].maximum != "no finite maximum"
    for life in fits:
        assert _at_its_limit(life, np.ones(life._n_covariates())) is None
    assert _at_its_limit(sp.Weibull.fit(X, c=C), None) is None


@pytest.mark.parametrize("order", [[0, 1], [1, 0]])
@pytest.mark.parametrize("name", MODELS)
def test_a_covariate_with_a_stand_in_has_no_known_limit(name, order):
    # No unit that survived has a 0 in either column, so that either
    # coefficient can run off and the other stay: which one a search took
    # differs by model and by processor, and a unit with one of the two alone
    # has no limit.
    both = np.column_stack([GROUP, np.r_[np.zeros(5), 2.0, 1, 2, 1]])
    life = _life(MODELS[name], both[:, order])
    assert life.maximum == "no finite maximum"
    rows = [[1.0, 1.0], [1.0, 0.5], [1.0, 0.0], [0.0, 1.0]]
    assert _at_its_limit(life, rows) is None
    # Whichever is named, and to whichever side
    for column in (0, 1):
        for end in (-np.inf, np.inf):
            life._runaway = {life.k_dist + column: end}
            assert _at_its_limit(life, rows) is None


def test_the_only_way_off_is_read_from_the_data():
    others = np.r_[np.zeros(5), 2.0, 1, 2, 1]
    both = np.column_stack([GROUP, others])
    # Beside a covariate that the failures differ in, there is one way
    apart = np.r_[1.0, 0, 1, 1, 0, 1, 0, 1, 0]
    assert _only_way_off(0, np.column_stack([GROUP, apart]), C)
    assert _only_way_off(0, GROUP[:, None], C)
    assert not _only_way_off(0, both, C) and not _only_way_off(1, both, C)
    # With a unit that has the first covariate alone the first has to go,
    # but the second is free to go with it
    alone = both.copy()
    alone[-1, 1] = 0.0
    assert not _only_way_off(0, alone, C)
    # Units found failed go the other way: with both kinds off 0 on one side
    # there is no way at all along the column
    found = C.copy()
    found[-1] = -1
    assert not _only_way_off(0, GROUP[:, None], found)
    assert _only_way_off(0, GROUP[:, None], -C)
    # An interval has a side for each end
    assert not _only_way_off(0, GROUP[:, None], 2 * C)


def test_a_verdict_that_lacks_the_baseline_is_not_trusted():
    # Where the units that failed are not at 0 their lives would move with
    # the coefficient: the verdict alone is not enough.
    life = _life(MODELS["aft"], 1.0 + GROUP[:, None])
    life._runaway = {2: -np.inf}
    assert _at_its_limit(life, [1.0]) is None


@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_the_bounds_come_to_the_limit_without_a_numpy_warning(on):
    rng = np.random.default_rng(0)
    stress = np.repeat([0.0, 1.0], 7)
    rate = np.exp(rng.normal(0, 0.25, 14)) * np.where(stress == 1, 1.5, 1.0)
    unit = np.repeat(np.arange(14), 6)
    x = np.tile(np.arange(1.0, 7.0), 14)
    y = rate[unit] * x + rng.normal(0, 0.05, x.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.DegradationAnalysis.fit(
            x,
            y,
            unit,
            threshold=12.0,
            Z=stress[unit][:, None],
            censored_units=[9, 10, 11, 12, 13],
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        low, high = model.cb(
            [12.0],
            Z=[[1.0]],
            on=on,
            method="bootstrap",
            n_boot=60,
            random_state=1,
        )[0]
    assert not [w for w in caught if issubclass(w.category, RuntimeWarning)]
    if on == "sf":
        assert high == 1.0
    else:
        assert 0.0 <= low < 1e-200
