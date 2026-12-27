"""A lower bound on a time that ran off with the offset says so (#2043).

On lives truncated from the left a model with an offset can tend to a
simpler one as the offset falls. A Rayleigh's likelihood levels off, and an
Exponential's does not depend on it at all. A quantile and the mean
are those of all lives, not only of the ones in the window, and fall with
the offset, so the lower bound on them is minus infinity. The search
stopped at about -3e7 and gave that, with no warning. The Exponential's
region is worked out from its formula now
(``test_exponential_offset_region.py``), and its end is minus infinity.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp

TL = 20.0
X = np.round(TL + 9 * np.random.default_rng(2).exponential(1, 40), 3)


def _said(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = np.ravel(call())
    far = [w for w in caught if "ranges of the data below" in str(w.message)]
    return out, far


def _rayleigh_drop(gamma, median, model):
    """The drop at the Rayleigh with this offset and median."""
    scale = (median - gamma) ** 2 / (2 * np.log(2))
    # (x - g)**2 - (tl - g)**2, without the loss of digits
    past = (X - TL) * (X + TL - 2 * gamma)
    nll = (past / (2 * scale) - np.log((X - gamma) / scale)).sum()
    return 2 * (nll - model.neg_ll())


def test_a_bound_that_ran_off_with_the_offset_says_so():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Rayleigh.fit(X, offset=True, tl=TL)
    assert model.maximum == "not proven"
    for ask in (
        lambda **k: model.quantile_cb(0.5, method="lr", **k),
        lambda **k: model.mean_cb(method="lr", **k),
    ):
        found, (warning,) = _said(ask)
        assert found[0] < -1e6 and np.isfinite(found[1])
        text = str(warning.message)
        assert "the end may be minus infinity" in text
        assert "fixed={'gamma': value}" in text
        assert len(_said(lambda: ask(bound="lower"))[1]) == 1
        # The other end is one, and nothing is said of it
        assert not _said(lambda: ask(bound="upper"))[1]


def test_the_end_is_minus_infinity():
    # A member with its median a thousand times as far down as the bound is
    # well inside the 95% level's 3.84
    model = sp.Rayleigh.fit(X, offset=True, tl=TL)
    rate = 1 / (X - TL).mean()
    gamma = -1e11
    median = gamma + np.sqrt(-2 * np.log(2) * gamma / rate)
    assert median < -9e10
    drop = _rayleigh_drop(gamma, median, model)
    assert drop < 3.84
    # It is the exponential decay's, which the family tends to
    decay = X.size * (1 + np.log((X - TL).mean()))
    assert drop == pytest.approx(2 * (decay - model.neg_ll()), abs=1e-4)


def test_a_bound_near_the_data_says_nothing():
    # The offset known, the lives not truncated, and a level that leaves
    # the simpler model out (its lower end is -74)
    def rayleigh(x, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sp.Rayleigh.fit(x, **kwargs)

    other = np.round(TL + 9 * np.random.default_rng(24).exponential(1, 40), 3)
    for model in (
        rayleigh(X, offset=True, tl=TL, fixed={"gamma": 0.0}),
        rayleigh(X, offset=True),
        rayleigh(other, offset=True, tl=TL),
    ):
        found, far = _said(lambda: model.quantile_cb(0.5, method="lr"))
        assert found[0] > -1e3 and not far
