"""The laws with a share that never fails that a family with ``lfp=True`` runs
to on units that all entered late, and the fits that stop on the way there.

24 of 60 LogLogistic fits to lives with a power law's tail did, with an
``alpha`` of anything from 1e-17 to 0.2, and passed the checks of a maximum."""

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import expit

import surpyval as surv
from surpyval.tests._helpers import quietly
from surpyval.univariate.parametric.fitters._share_law import (
    power_law_with_share,
)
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


def _log_logistic(mp, x, c, alpha, beta, odds):
    """The log-likelihood of failures and running units that were alive at
    ``ENTRY``, in mpmath's digits: ``odds`` units never fail for each one of
    a LogLogistic life. (A share next to 1 would lose them.)"""

    def alive(t):
        return 1 / (1 + (mp.mpf(t) / alpha) ** beta)

    entered = odds + alive(ENTRY)
    total = mp.mpf(0)
    for t, code in zip(x.tolist(), c):
        s = alive(t)
        chance = beta / mp.mpf(t) * s * (1 - s) if code == 0 else odds + s
        total += mp.log(chance / entered)
    return total


def _own(x, c, tl, logs):
    """The best of the laws on rows of ``x`` (``[from, to]`` where ``c`` is
    2), by its probabilities: ``(log-likelihood, h, immune share)``."""
    first = np.min(tl)

    def ll(h, immune):
        def alive(t):
            age = np.log(t / first) if logs else t - first
            return immune + (1 - immune) * np.exp(-h * age)

        total = 0.0
        for row, code, entry in zip(x, c, tl):
            t = np.atleast_1d(row).astype(float)
            if code == 0:
                slope = h * (alive(t[0]) - immune)
                chance = slope / t[0] if logs else slope
            elif code == 1:
                chance = alive(t[0])
            elif code == -1:
                chance = alive(entry) - alive(t[0])
            else:
                chance = alive(t[0]) - alive(t[1])
            total += np.log(chance / alive(entry))
        return total

    with np.errstate(all="ignore"):
        best = min(
            (
                minimize(
                    lambda u: -ll(np.exp(u[0]), expit(u[1])),
                    (a, b),
                    method="Nelder-Mead",
                    options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 4000},
                )
                for a in (-2.0, 0.0, 1.0)
                for b in (-6.0, -1.0, 1.0)
            ),
            key=lambda found: found.fun,
        )
    return -best.fun, np.exp(best.x[0]), expit(best.x[1])


@pytest.mark.parametrize("family", ["LogNormal", "Weibull", "Normal"])
@pytest.mark.parametrize("seed", [41011, 41020, 41039])
def test_the_law_is_the_best_by_its_own_probabilities(family, seed):
    x, c = _power_tailed(seed)
    dist = getattr(surv, family)
    # Entries of two kinds, an interval and a unit found failed among them
    tl = np.where(np.arange(len(x)) % 3 == 0, 4.0, ENTRY)
    rows = [[v, v] for v in x]
    codes = c.copy()
    rows[0], codes[0] = [6.0, 9.0], 2
    codes[1] = -1
    found = power_law_with_share(dist, SurpyvalData(rows, codes, tl=tl))
    own = _own(
        [r if k == 2 else r[0] for r, k in zip(rows, codes)],
        codes,
        tl,
        family != "Normal",
    )
    assert found.log_likelihood == pytest.approx(own[0], abs=1e-7)
    assert found.at == pytest.approx(own[1], rel=1e-3)


def test_where_there_is_no_such_law():
    x = np.array([6.0, 7.0, 9.0, 12.0])
    c = np.array([0, 0, 0, 1])
    late = SurpyvalData(x, c, tl=5.0)
    assert power_law_with_share(surv.LogNormal, late) is not None
    # A family of no place and spread, a unit seen from the start, one that is
    # only seen up to an age, and no failure
    assert power_law_with_share(surv.Gamma, late) is None
    one_early = SurpyvalData(x, c, tl=[0.0, 5.0, 5.0, 5.0])
    assert power_law_with_share(surv.LogNormal, one_early) is None
    limited = SurpyvalData(x, c, tl=5.0, tr=[np.inf, np.inf, 20.0, np.inf])
    assert power_law_with_share(surv.LogNormal, limited) is None
    running = SurpyvalData(x, np.ones(4, int), tl=5.0)
    assert power_law_with_share(surv.LogNormal, running) is None


@pytest.mark.parametrize("seed", [41011, 41024, 41036, 41039, 41044])
def test_a_fit_on_the_way_to_it_has_no_maximum(seed):
    x, c = _power_tailed(seed)
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = surv.LogLogistic.fit(x, c=c, tl=ENTRY, lfp=True)
    assert model.maximum == "no finite maximum"
    _, h, immune = _own(x, c, np.full(len(x), ENTRY), True)

    # A LogLogistic with an alpha of 5 e^-400, a beta of h, and as many units
    # immune at the entry, is more likely than the fit. In 40 digits, and at
    # the best h and share: the fit can be 2e-11 below it, and is up to 7e-8
    # off in doubles, as its share is within 1e-7 of 1
    mp = pytest.importorskip("mpmath").mp

    def member(h, immune):
        alpha = ENTRY * mp.exp(-400)
        odds = immune / (1 - immune) / (1 + mp.exp(400 * h))
        return _log_logistic(mp, x, c, alpha, h, odds)

    with mp.workdps(40):
        slopes = [
            lambda *at, order=order: mp.diff(member, at, order)
            for order in ((1, 0), (0, 1))
        ]
        best = mp.findroot(slopes, (float(h), float(immune)))
        share = mp.mpf(float(model.lfp_p))
        alpha, beta = (mp.mpf(float(v)) for v in model.params)
        fit = _log_logistic(mp, x, c, alpha, beta, (1 - share) / share)
        assert fit < member(*best)


def test_a_fit_above_it_keeps_its_maximum():
    above = 0
    for seed in range(41000, 41010):
        x, c = _power_tailed(seed)
        model = quietly(surv.LogLogistic.fit, x, c=c, tl=ENTRY, lfp=True)
        law = _own(x, c, np.full(len(x), ENTRY), True)[0]
        if -model.neg_ll() > law + 1e-4:
            above += 1
            assert model.maximum != "no finite maximum"
    assert above >= 3
