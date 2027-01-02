"""The proof that a change in ``YamadaDelayedS`` or ``RayleighDefects`` is the
most likely (``parametric/_rising_change_proof.py``), against the likelihood
written out here over a grid of both paces. The seeds were fixed before the
results were seen."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import ChangePoint, RayleighDefects, YamadaDelayedS
from surpyval.recurrent.parametric._change_point_proof import (
    no_best_change,
    prove_change,
)
from surpyval.recurrent.parametric._change_point_search import ChangeTimes
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

MODELS = {YamadaDelayedS: 1, RayleighDefects: 2}
SEED = 20261226


def history(rng, n):
    start = [0.0, 0.0, 2.0][rng.integers(3)]
    shape = rng.uniform(0.8, 3.0, 2)
    x = np.sort(start + (10.0 - start) * rng.beta(*shape, n))
    return x, start


def data_of(x, start):
    return handle_xicn(
        [*x, 10.0],
        c=[0] * len(x) + [1],
        tl=start,
        as_recurrent_data=True,
    )


def log_likelihoods(k, x, start, tau, b, c, just_before=False):
    """At the best scale, for the paces ``b`` and ``c`` (arrays)."""
    b, c = b[..., None], c[..., None]
    late = x >= tau if just_before else x > tau
    v = np.where(late, b * tau + c * (x - tau), b * x)
    logs = np.log(v) - v**k / k + np.log(np.where(late, c, b))
    low, high = b * start, b * tau + c * (10.0 - tau)
    if k == 1:
        whole = (1 + low) * np.exp(-low) - (1 + high) * np.exp(-high)
    else:
        whole = np.exp(-(low**2) / 2) - np.exp(-(high**2) / 2)
    n, whole = x.size, whole[..., 0]
    # (where it is next to nothing, its digits are lost)
    whole = np.where(whole > 1e-290, whole, np.nan)
    return np.sum(logs, axis=-1) + n * (np.log(n / whole) - 1.0)


def grid():
    b = np.exp(np.linspace(-4.0, 3.0, 141))
    return np.meshgrid(b, b * np.exp(1e-3))


@pytest.mark.parametrize("dist", MODELS)
def test_no_change_is_more_likely(dist):
    rng = np.random.default_rng([SEED, 1, MODELS[dist]])
    proven = none = 0
    for _ in range(40):
        x, start = history(rng, int(rng.integers(4, 30)))
        tau = float(rng.choice(x[:-1]))
        data = data_of(x, start)
        with np.errstate(all="ignore"):
            top = np.nanmax(
                log_likelihoods(MODELS[dist], x, start, tau, *grid())
            )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = ChangePoint(dist, tau=tau).fit(data)
            except NoFiniteMaximumError:
                none += 1
                assert no_best_change(dist, data, tau=tau)
                continue
        value = -model.neg_ll()
        assert top <= value + 1e-6
        # (made on request: it takes a third of the fit's time or more)
        assert model.maximum != "verified"
        check = model.maximum_check()
        if check.status != "proven":
            continue
        proven += 1
        assert check.gap <= 1e-6 and check.theorem.endswith("Theorem 15b")
        assert not no_best_change(dist, data, tau=tau)
        # A value that is too low is found out, with a better curve
        gap, better = prove_change(dist, data, value - 3e-6, tau=tau)
        assert gap is None
        when, (_, shape, ratio) = better
        b = shape if dist is YamadaDelayedS else 1.0 / shape
        found = log_likelihoods(
            MODELS[dist], x, start, when, np.array([b]), np.array([b * ratio])
        )
        assert found[0] > value - 2e-6
    assert proven > 15 and none > 3


@pytest.mark.parametrize("dist", MODELS)
def test_an_estimated_time_is_the_best_of_all(dist):
    rng = np.random.default_rng([SEED, 2, MODELS[dist]])
    proven = 0
    for _ in range(12):
        x, start = history(rng, int(rng.integers(8, 20)))
        data = data_of(x, start)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = ChangePoint(dist).fit(data)
            except NoFiniteMaximumError:
                continue
        if model.maximum_check().status != "proven":
            continue
        proven += 1
        value = -model.neg_ll()
        # At the ends of the stretches, and inside them
        for low, high in ChangeTimes(dist, data, 0.0, None).stretches:
            for share in (0.0, 0.3, 0.7, 1.0):
                tau = low + share * (high - low)
                with np.errstate(all="ignore"):
                    top = np.nanmax(
                        log_likelihoods(
                            MODELS[dist],
                            x,
                            start,
                            tau,
                            *grid(),
                            just_before=share == 1.0,
                        )
                    )
                assert top <= value + 1e-6
    assert proven > 5
