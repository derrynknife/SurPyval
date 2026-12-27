"""A limited-failure fit whose share is 1 is the fit without a share, and is
judged as it: where the family's own likelihood has no maximum at those
parameters, neither has this one's.

A LogNormal with a share on lives with a power law's tail, all seen from an
age on, stopped at ``mu`` = -63057 with a share of 1 and passed the checks of a
maximum, where the fit without a share is refused: it has none."""

import itertools

import numpy as np
import pytest

import surpyval as surv
from surpyval.tests._helpers import quietly
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    best_limit,
    likelihood_at,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval.utils.surpyval_data import SurpyvalData

ENTRY = 5.0


def _power_tailed(seed):
    """Lives from 5 on with a power law's tail, some of which never end."""
    rng = np.random.default_rng(seed)
    n = int(rng.integers(25, 120))
    x = ENTRY * (1 - rng.uniform(size=n)) ** (-1 / rng.uniform(0.6, 3))
    share, x = rng.uniform(0.4, 1), np.round(x, 4)
    x = np.where(rng.uniform(size=n) < share, x, 1e9)
    end = min(round(float(np.quantile(x, rng.uniform(0.3, 0.9))), 3), 60.0)
    c = (x > end).astype(int)
    x = np.minimum(x, end)
    return x[x > ENTRY], c[x > ENTRY]


def _power_law(x, c):
    """The log-likelihood of the best power law from the entry on, with every
    unit able to fail: ``a (5 / x) ** a / x``, whose ``a`` is the failures over
    the sum of ``log(x / 5)``."""
    a = np.sum(c == 0) / np.sum(np.log(x / ENTRY))
    log_f = np.log(a / x) - a * np.log(x / ENTRY)
    return np.sum(np.where(c == 0, log_f, -a * np.log(x / ENTRY)))


@pytest.mark.parametrize("seed", [41014, 41043, 41045])
def test_a_share_of_1_on_the_way_to_a_power_law(seed):
    x, c = _power_tailed(seed)
    with pytest.raises(NoFiniteMaximumError):
        surv.LogNormal.fit(x, c=c, tl=ENTRY)
    with pytest.warns(UserWarning, match="No finite maximum.*lfp_p is 1"):
        model = surv.LogNormal.fit(x, c=c, tl=ENTRY, lfp=True)
    assert model.maximum == "no finite maximum"
    # The law it is on its way to is more likely than it, by the closed form
    # and by the package's own
    law = _power_law(x, c)
    data = SurpyvalData(x, c, tl=ENTRY)
    limit = best_limit(surv.LogNormal, data)
    assert limit.log_likelihood == pytest.approx(law, abs=1e-8)
    assert model.lfp_p == 1.0
    assert likelihood_at(surv.LogNormal, data, model.params) < law
    assert -model.neg_ll() < law


def test_a_more_likely_point_is_not_left_for_it():
    # It was taken for a maximum, and kept over a point with a share below 1
    # that is 0.026 more likely, as that one is on the way to a limit
    x, c = _power_tailed(41047)
    model = quietly(surv.LogNormal.fit, x, c=c, tl=ENTRY, lfp=True)
    assert model.maximum == "no finite maximum"
    assert model.lfp_p < 1.0
    assert -model.neg_ll() > _power_law(x, c) + 0.02


def _rows():
    kinds = [(age, c) for age in (1.0, 2.0, 4.0) for c in (-1, 0, 1)]
    for rows in itertools.combinations_with_replacement(kinds, 3):
        x, c = (np.array(v) for v in zip(*rows))
        yield x, c


@pytest.mark.parametrize("family", ["LogNormal", "Weibull", "LogLogistic"])
def test_every_small_sample_agrees_with_the_fit_without_a_share(family):
    """Of three units entered at 0.5, found failed, failing or running at 1,
    2 or 4: wherever the share is 1 the two fits are the same, and one has a
    maximum where the other has."""
    dist = getattr(surv, family)
    seen = 0
    for x, c in _rows():
        try:
            with_share = quietly(dist.fit, x, c=c, tl=0.5, lfp=True)
        except NoFiniteMaximumError:
            continue
        if with_share.lfp_p != 1.0:
            continue
        without = quietly(dist.fit, x, c=c, tl=0.5)
        seen += 1
        assert with_share.neg_ll() == pytest.approx(without.neg_ll(), abs=1e-7)
        none = "no finite maximum"
        assert (with_share.maximum == none) == (without.maximum == none)
    assert seen > 10
