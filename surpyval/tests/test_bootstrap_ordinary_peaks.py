"""Bootstrap refits kept at an ordinary peak that is not the highest point of
the likelihood are counted in the warning about the refits, where the fit
itself warns that a better one is known; no bound changes."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

import surpyval as sp
from surpyval._bootstrap import Resampling, bootstrap_draws
from surpyval.recurrent import GeneralizedRenewal
from surpyval.utils.no_maximum import (
    BootstrapRefitWarning,
    warn_local_maximum,
)

#: Two items: of the three resamples there are, only the data themselves have
#: no better fit known (each item alone, drawn twice, has first gaps that are
#: equal: Theorem 17 of docs/proofs/repair.rst)
TWO = {
    "x": [13.198, 26.222, 32.928, 44.872]
    + [8.22, 21.96, 30.006, 43.693, 49.158, 57.568],
    "i": [0] * 4 + [1] * 6,
    "c": [0] * 3 + [1] + [0] * 5 + [1],
}


def _said(call, *args, **how):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = call(*args, **how)
    return out, [
        w.message
        for w in caught
        if isinstance(w.message, BootstrapRefitWarning)
    ]


def test_refits_at_an_ordinary_peak_are_counted():
    # 0.36 warned of these ten, as "unverified": they had run off. They are
    # kept at a peak near the data now
    model = GeneralizedRenewal.fit(**TWO, dist=sp.LogNormal, kijima="i")
    rng, one_item = np.random.default_rng(1), 0
    for _ in range(15):
        one_item += len(set(rng.integers(0, 2, size=2))) == 1
    assert one_item == 10
    bound, said = _said(
        model.param_cb, "mu", method="bootstrap", n_boot=15, random_state=1
    )
    assert np.all(np.isfinite(bound))
    assert len(said) == 1 and said[0].local == one_item
    assert said[0].unverified == said[0].no_maximum == 0
    text = str(said[0])
    assert text.startswith("10 of the 15 bootstrap refits did not reach")
    assert "10 at an ordinary peak that is not the highest" in text
    assert "treat the bounds as rough" in text


def test_nothing_is_said_where_every_refit_is_right():
    rng = np.random.default_rng(20261228)
    gaps = 10 * rng.weibull(2.0, size=(12, 5))
    x, i = np.cumsum(gaps, axis=1).ravel(), np.repeat(np.arange(12), 5)
    model = GeneralizedRenewal.fit(x, i=i, dist=sp.Rayleigh, kijima="i")
    _, said = _said(
        model.param_cb, "q", method="bootstrap", n_boot=20, random_state=1
    )
    assert not said


def test_nor_where_a_local_maximum_is_the_usual_estimate():
    # A fit with an offset is at a local maximum whatever the data, and warns
    # of nothing: so do its refits
    x = [11.02, 11.37, 11.87, 13.42, 13.74, 14.09, 14.39, 15.0, 15.64]
    model = sp.Weibull.fit(x, offset=True)
    assert model.maximum == "local maximum"
    boot, said = _said(model.bootstrap, 6, random_state=1)
    assert "local maximum" in {fit.maximum for fit in boot.models}
    assert all(w.local == 0 for w in said)


@pytest.mark.parametrize("warns", [True, False])
@pytest.mark.parametrize("count", [2, 3])
def test_a_few_in_a_hundred_are_let_be(count, warns):
    # The same share as for the refits at an unverified maximum
    drawn = iter(range(100))

    def refit(resample):
        local = next(drawn) < count
        if local and warns:
            warn_local_maximum("a limit fits better", "Mind it", "look")
        return SimpleNamespace(
            maximum="local maximum" if local else "not proven"
        )

    fits = bootstrap_draws(Resampling([1, 1], refit), None, 100, 1)
    assert fits.local == (count if warns else 0) and len(fits.fits) == 100
    _, said = _said(fits.warn)
    assert [w.local for w in said] == [3] * (warns and count == 3)
