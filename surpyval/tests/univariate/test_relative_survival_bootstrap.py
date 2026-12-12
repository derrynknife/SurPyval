"""``RelativeSurvival.cb(method='bootstrap')`` (#1637): the case bootstrap
of net survival.

Checked against the ideal bootstrap, enumerated in exact arithmetic on a
tiny sample (Ederer II with a constant population hazard, where the
cumulative excess hazard is rational), and against the public ``fit`` of
the rows each resample draws, on the same stream of random numbers.
"""

import itertools
import warnings
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest

import surpyval as sp
from surpyval.utils.linalg import bootstrap_quantile
from surpyval.utils.no_maximum import BootstrapRefitWarning

# -- the ideal bootstrap, enumerated ------------------------------------------

X5 = [1, 2, 3, 4, 5]
C5 = [0, 1, 0, 0, 1]
RATE = Fraction(1, 50)


def _excess_hazard(drawn, t):
    """Ederer II's cumulative excess hazard at ``t`` of the units
    ``drawn`` (indices into X5, with repeats), with the constant
    population hazard RATE, in exact arithmetic: the Nelson-Aalen
    estimate less RATE times the time followed (held past the last time,
    as the estimate is). None for a resample with no events, which fit
    refuses."""
    if all(C5[i] == 1 for i in drawn):
        return None
    H = Fraction(0)
    for u in sorted({X5[i] for i in drawn if C5[i] == 0}):
        if u > t:
            break
        r = sum(1 for i in drawn if X5[i] >= u)
        d = sum(1 for i in drawn if X5[i] == u and C5[i] == 0)
        H += Fraction(d, r)
    return H - RATE * min(Fraction(t), max(X5[i] for i in drawn))


def _ideal_quantile(values, p):
    kept = [v for v in values if v is not None]
    G = Counter(kept)
    cumulative, steps = Fraction(0), []
    for value in sorted(G):
        cumulative += Fraction(G[value], len(kept))
        steps.append((value, cumulative))
    q = next(v for v, cum in steps if cum >= p)
    return q, min(abs(cum - p) for _, cum in steps)


def _model5():
    table = sp.RateTable([float(RATE)], ages=[0])
    return sp.RelativeSurvival.fit(
        X5, c=C5, rate_table=table, age=60, method="ederer2"
    )


def test_the_refits_are_the_exact_ederer_ii_estimates():
    from surpyval._bootstrap import Resample

    model = _model5()
    rs = model._resampling()
    for drawn in itertools.product(range(5), repeat=5):
        value = _excess_hazard(drawn, 3.5)
        counts = np.bincount(drawn, minlength=5)
        resample = Resample(counts, np.sort(drawn))
        if value is None:
            with pytest.raises(ValueError, match="no events"):
                rs.refit(resample)
            continue
        got = rs.refit(resample).Hf(3.5)
        assert got == pytest.approx(float(value), rel=1e-13, abs=1e-14)


@pytest.mark.parametrize("t, alpha_ci", [(2.5, 0.3)])
def test_bootstrap_is_the_ideal_bootstraps_percentile_interval(t, alpha_ci):
    # Each level is at least five standard errors of the refits' empirical
    # CDF from every step of the ideal bootstrap's CDF.
    every = list(itertools.product(range(5), repeat=5))
    exact = [_excess_hazard(drawn, t) for drawn in every]
    # 32 of the 3125 resamples have no events (units 2 and 5 only).
    assert sum(v is None for v in exact) == 32
    want = []
    for p in (alpha_ci / 2, 1 - alpha_ci / 2):
        q, margin = _ideal_quantile(exact, Fraction(p).limit_denominator(100))
        assert margin >= 5 * np.sqrt(p * (1 - p) / 4900)
        want.append(float(q))
    model = _model5()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", BootstrapRefitWarning)
        got = model.cb(
            t,
            on="Hf",
            alpha_ci=alpha_ci,
            method="bootstrap",
            n_boot=4999,
            random_state=12,
        )
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


# -- the refits, by hand ------------------------------------------------------

AGES = np.arange(0, 121)
TABLE = sp.RateTable(5e-4 * np.exp(0.08 * AGES), ages=AGES)
X = [0.5, 1.2, 2.0, 2.4, 3.1, 3.3, 4.0, 4.6, 5.2, 6.0, 6.5, 7.0]
C = [0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1]
AGE = [55, 61, 70, 48, 66, 72, 59, 63, 77, 52, 68, 60]
Q = np.array([0.25, 1.0, 3.2, 6.8, 9.0])


@pytest.mark.parametrize("method", ["pohar-perme", "ederer2"])
@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
def test_bootstrap_is_the_hand_refits_percentiles(method, on):
    model = sp.RelativeSurvival.fit(
        X, c=C, rate_table=TABLE, age=AGE, method=method
    )
    rs = model._resampling()
    rng = np.random.default_rng(21)
    draws = []
    for _ in range(50):
        rows = rs.draw(rng).drawn
        refit = sp.RelativeSurvival.fit(
            np.asarray(X)[rows],
            c=np.asarray(C)[rows],
            rate_table=TABLE,
            age=np.asarray(AGE)[rows],
            method=method,
        )
        # Past the model's last time (7) the bounds are those at it; past
        # a refit's own last time it is missing, unless every unit at risk
        # then failed.
        q = np.minimum(Q, 7.0)
        value = {"sf": refit.sf, "ff": refit.ff, "Hf": refit.Hf}[on](q)
        if refit.at_risk[-1] != refit.events[-1]:
            value = np.where(q > refit.x[-1], np.nan, value)
        draws.append(value)
    draws = np.array(draws)
    assert np.any(np.isnan(draws))
    want = np.stack(
        [
            bootstrap_quantile(draws, 0.025, nan_skip=True),
            bootstrap_quantile(draws, 0.975, nan_skip=True),
        ],
        axis=-1,
    )
    got = model.cb(Q, on=on, method="bootstrap", n_boot=50, random_state=21)
    np.testing.assert_allclose(got, want, rtol=1e-12)
    lower = model.cb(
        Q,
        on=on,
        bound="lower",
        method="bootstrap",
        n_boot=50,
        random_state=21,
        alpha_ci=0.025,
    )
    np.testing.assert_array_equal(lower, got[:, 0])


def test_resamples_without_events_are_left_out_and_counted():
    # Two events among eight units: a resample with neither is refused by
    # fit, so it is left out and counted in the one warning.
    model = sp.RelativeSurvival.fit(
        X[:8], c=[1, 1, 1, 0, 1, 1, 0, 1], rate_table=TABLE, age=AGE[:8]
    )
    rs = model._resampling()
    rng = np.random.default_rng(5)
    none = sum(
        not np.any(
            np.asarray([1, 1, 1, 0, 1, 1, 0, 1])[rs.draw(rng).drawn] == 0
        )
        for _ in range(200)
    )
    assert none > 0
    with pytest.warns(BootstrapRefitWarning) as caught:
        model.cb([1.0, 3.0], method="bootstrap", n_boot=200, random_state=5)
    message = str(caught[0].message)
    assert f"{none} of the 200 bootstrap refits failed" in message
    assert "a resample with no events" in message
    assert caught[0].message.failed == none


def test_a_row_of_count_n_is_n_units():
    # The units are drawn one by one, so a row of count 2 and the same
    # row twice give the same resamples on the same seed.
    kw = dict(rate_table=TABLE)
    model = sp.RelativeSurvival.fit(
        [1.0, 2.0, 3.0], c=[0, 1, 0], n=[3, 2, 4], age=[60, 65, 70], **kw
    )
    rows = sp.RelativeSurvival.fit(
        [1.0] * 3 + [2.0] * 2 + [3.0] * 4,
        c=[0] * 3 + [1] * 2 + [0] * 4,
        age=[60] * 3 + [65] * 2 + [70] * 4,
        **kw,
    )
    boot = dict(method="bootstrap", n_boot=40, random_state=3)
    # (the same refits, up to the order the counts are summed in)
    np.testing.assert_allclose(
        model.cb([1.5, 2.5], **boot), rows.cb([1.5, 2.5], **boot), rtol=1e-14
    )


def test_refusals():
    model = sp.RelativeSurvival.fit(X, c=C, rate_table=TABLE, age=AGE)
    with pytest.raises(ValueError, match="n_boot is for method='bootstrap'"):
        model.cb(Q, n_boot=5)
    with pytest.raises(ValueError, match="no likelihood-ratio bound"):
        model.cb(Q, method="lr")
    with pytest.raises(ValueError, match="'n_boot' must be"):
        model.cb(Q, method="bootstrap", n_boot=0)
    restored = sp.RelativeSurvival.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="does not carry") as info:
        restored.cb(Q, method="bootstrap")
    assert "Use method='wald' (the default), or refit the model" in str(
        info.value
    )


def test_a_time_more_than_half_the_refits_miss_is_refused(monkeypatch):
    # The engine's past-half rule (#1752), on resamples given, not drawn:
    # 4 of 7 leave out the unit with the last time, so end before 6.8
    # (and 9.0, held at the last time 7), more than half: those bounds
    # are refused (nan). The earlier times keep the hand refits'
    # percentiles.
    from surpyval.tests._helpers import script_resamples, without

    model = sp.RelativeSurvival.fit(X, c=C, rate_table=TABLE, age=AGE)
    resamples = without(int(np.argmax(X)), len(X), n_with=3, n_without=4)
    q = np.minimum(Q, 7.0)
    draws = []
    for rows in resamples:
        refit = sp.RelativeSurvival.fit(
            np.asarray(X)[rows],
            c=np.asarray(C)[rows],
            rate_table=TABLE,
            age=np.asarray(AGE)[rows],
        )
        value = refit.sf(q)
        if refit.at_risk[-1] != refit.events[-1]:
            value = np.where(q > refit.x[-1], np.nan, value)
        draws.append(value)
    draws = np.array(draws)
    np.testing.assert_array_equal(np.isnan(draws).sum(axis=0), [0, 0, 0, 4, 4])
    script_resamples(monkeypatch, resamples)
    with pytest.warns(
        UserWarning,
        match=r"2 of the 5 values.*index 3 \(4 of 7\), index 4 \(4 of 7\)",
    ):
        got = model.cb(Q, method="bootstrap", n_boot=7, random_state=0)
    assert np.all(np.isnan(got[3:]))
    want = np.stack(
        [
            bootstrap_quantile(draws[:, :3], 0.025, nan_skip=True),
            bootstrap_quantile(draws[:, :3], 0.975, nan_skip=True),
        ],
        axis=-1,
    )
    np.testing.assert_allclose(got[:3], want, rtol=1e-13)
