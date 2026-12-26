"""``GhoshLin``, the proportional means model with a terminal event.

Each check is against something computed another way: the estimating
equation written out as loops over the units and times (the same loops,
with a unit leaving after its event, give ``FineGray``'s coefficients);
``AndersenGill`` without terminal events; ``TerminalMCF`` without
covariates; the ratio of the mean counts with everyone followed to the
end; the jackknife over the units; and data simulated so that the model
holds (``_ghosh_lin_sims``). The coverage of the intervals is in
``tests/calibration/test_coverage_ghosh_lin.py``."""

import json
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import root

import surpyval as sp
from surpyval.recurrent import AndersenGill, GhoshLin, TerminalMCF
from surpyval.recurrent.regression import GhoshLinModel
from surpyval.tests.recurrent import _ghosh_lin_sims as sims
from surpyval.tests.recurrent.test_terminal_mcf import _histories
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway


def _data(rng, units, p=2, **kw):
    """Histories with covariates, constant within the unit."""
    d = _histories(rng, units, **kw)
    Z = np.column_stack(
        [rng.integers(0, 2, units), rng.normal(size=units)]
    ).astype(float)[:, :p]
    return {**d, "Z": Z[d["i"]]}


def _equation(d, beta, leaves=False):
    """The estimating equation and the baseline's steps, from their
    definition: a loop over the event times and, at each, the units.

    ``leaves`` takes a unit out of the risk set after its event and does
    not count its end as an end of observation: with one event at most a
    unit, Fine and Gray's equation."""
    units = []
    for k in np.unique(d["i"]):
        mine = d["i"] == k
        close = mine & (d["c"] == 1)
        units.append(
            {
                "events": d["x"][mine & (d["c"] == 0)],
                "end": d["x"][close][0],
                "dead": d["terminal"][close][0] == 1,
                "z": d["Z"][close][0],
            }
        )
    if leaves:
        for u in units:
            u["had"] = bool(u["events"].size)
            u["end"] = u["events"][0] if u["had"] else u["end"]
    for u in units:
        u["stops"] = not u["dead"] and not u.get("had")
    stops = [u for u in units if u["stops"]]

    def G(t):
        """The chance of being under observation just before ``t``; at a
        time the terminal events come before the ends of observation."""
        out = 1.0
        for s in sorted({u["end"] for u in stops if u["end"] < t}):
            at_risk = sum(
                u["end"] > s or (u["end"] == s and u["stops"]) for u in units
            )
            out *= 1 - sum(u["end"] == s for u in stops) / at_risk
        return out

    score, steps = np.zeros(len(beta)), []
    for t in np.unique(d["x"][d["c"] == 0]):
        s0, s1 = 0.0, np.zeros(len(beta))
        for u in units:
            if t <= u["end"]:
                w = 1.0
            elif u["dead"] and not u.get("had"):
                w = G(t) / G(u["end"])
            else:
                continue
            s0 += w * np.exp(u["z"] @ beta)
            s1 += w * np.exp(u["z"] @ beta) * u["z"]
        for u in units:
            score += np.sum(u["events"] == t) * (u["z"] - s1 / s0)
        steps.append(sum(np.sum(u["events"] == t) for u in units) / s0)
    return score, np.cumsum(steps)


TIES = [
    pytest.param({}, id="continuous"),
    pytest.param({"grid": 1.0}, id="ties"),
]


@pytest.mark.parametrize("kw", TIES)
def test_solves_the_estimating_equation(kw):
    d = _data(np.random.default_rng(51), 40, **kw)
    model = GhoshLin.fit(**d)
    score, baseline = _equation(d, model.params)
    assert_allclose(score, 0.0, atol=1e-7)
    assert_allclose(model.mcf0, baseline, rtol=1e-9)
    # ... and is its only root near 0
    found = root(lambda b: _equation(d, b)[0], np.zeros(2), tol=1e-12)
    assert_allclose(found.x, model.params, rtol=1e-6)


@pytest.mark.parametrize("kw", TIES)
def test_the_maximum_is_proven_with_the_weights_held(kw):
    # The estimating equation is the gradient of a likelihood: integrated
    # from the fit to other coefficients, near and far, along the straight
    # line there, it never rises by more than the gap the fit gives
    d = _data(np.random.default_rng(63), 25, **kw)
    model = GhoshLin.fit(**d)
    assert model.maximum == "verified"
    assert 0 <= model.maximum_gap <= PROVEN_WITHIN
    rng = np.random.default_rng(64)
    nodes, weights = np.polynomial.legendre.leggauss(8)
    for size in (1e-6, 1e-3, 0.1, 1.0, 10.0):
        step = size * rng.normal(size=2)
        slope = [
            _equation(d, model.params + s * step)[0] @ step
            for s in (nodes + 1) / 2
        ]
        assert weights @ slope / 2 <= model.maximum_gap
    # Saved with its proof; a dictionary without one says less
    saved = json.loads(model.to_json())
    again = GhoshLinModel.from_dict(saved)
    assert again.maximum == "verified"
    assert again.maximum_gap == model.maximum_gap
    del saved["maximum_gap"]
    assert GhoshLinModel.from_dict(saved).maximum == "not proven"


def test_with_one_event_a_unit_it_is_fine_gray_but_for_who_stays():
    # Fine and Gray's model of the first event of each unit: the same
    # equation, but a unit leaves the risk set after its event.
    rng = np.random.default_rng(52)
    d = _data(rng, 60)
    first = np.ones(d["x"].size, dtype=bool)
    for k in np.unique(d["i"]):
        rows = np.flatnonzero((d["i"] == k) & (d["c"] == 0))
        first[rows[np.argsort(d["x"][rows])[1:]]] = False
    d = {k: v[first] for k, v in d.items()}
    close = d["c"] == 1
    x = d["x"][close].copy()
    e = np.where(d["terminal"][close] == 1, "end", None).astype(object)
    units = d["i"][close]
    for row in np.flatnonzero(~close):
        at = np.flatnonzero(units == d["i"][row])
        x[at], e[at] = d["x"][row], "event"
    gray = sp.FineGray.fit(x, d["Z"][close], e, event="event")
    assert_allclose(_equation(d, gray.beta, leaves=True)[0], 0.0, atol=1e-6)
    means = GhoshLin.fit(**d)
    assert_allclose(_equation(d, means.params)[0], 0.0, atol=1e-7)
    assert np.all(np.abs(means.params - gray.beta) > 1e-3)


def test_fine_gray_agrees_where_the_event_is_rare():
    # -log(1 - mu) is mu to within mu / 2 in proportion. Set before the
    # fit: coefficients within 0.02 and standard errors within 2%, for an
    # incidence of about 2%.
    rng = np.random.default_rng(53)
    m = 6000
    Z = np.column_stack([rng.integers(0, 2, m), rng.uniform(-1, 1, m)])
    event = rng.exponential(1 / (0.008 * np.exp(Z @ [0.5, -0.4])))
    dead = rng.exponential(1 / (0.2 * np.exp(Z @ [0.7, 0.3])))
    stop = rng.uniform(1, 6, m)
    end = np.minimum(dead, stop)
    had = event < end
    assert 0.01 < had.mean() < 0.03
    i = np.r_[np.flatnonzero(had), np.arange(m)]
    k = int(had.sum())
    means = GhoshLin.fit(
        np.r_[event[had], end],
        Z[i],
        i=i,
        c=np.r_[np.zeros(k), np.ones(m)].astype(int),
        terminal=np.r_[np.zeros(k), dead <= stop].astype(int),
    )
    e = np.where(dead <= stop, "end", None).astype(object)
    e[had] = "event"
    gray = sp.FineGray.fit(np.where(had, event, end), Z, e, event="event")
    assert_allclose(means.params, gray.beta, atol=0.02)
    assert_allclose(means.standard_errors(), gray.standard_errors(), rtol=0.02)


@pytest.mark.parametrize("kw", TIES)
def test_without_terminal_events_it_is_andersen_gill(kw):
    d = _data(np.random.default_rng(54), 50, p_end=0.0, **kw)
    if kw:
        # (AndersenGill refuses two events of one unit at one time, and
        # an event at its unit's end is before it here)
        row = np.column_stack([d["x"], d["i"], d["c"]])
        keep = np.unique(row, axis=0, return_index=True)[1]
        d = {k: v[keep] for k, v in d.items()}
    ours = GhoshLin.fit(**d)
    del d["terminal"]
    theirs = AndersenGill.fit(**d, tie_method="breslow")
    assert_allclose(ours.params, theirs.params, rtol=1e-7)
    assert_allclose(ours.covariance(), theirs.covariance(), rtol=1e-6)
    t = np.array([1.0, 4.0, 9.0])
    z = [1.0, -0.5]
    assert_allclose(ours.mcf(t, z), theirs.cif(t, z), rtol=1e-7)
    assert_allclose(ours.mcf_cb(t, z), theirs.cif_cb(t, z), rtol=1e-6)


@pytest.mark.parametrize("kw", TIES)
def test_without_an_effect_the_baseline_is_terminal_mcf(kw):
    d = _data(np.random.default_rng(55), 200, **kw)
    plain = TerminalMCF.fit(**{k: v for k, v in d.items() if k != "Z"})
    d["Z"] = np.ones((d["x"].size, 1))
    with pytest.warns(UserWarning, match="cannot be estimated"):
        model = GhoshLin.fit(**d)
    assert np.isnan(model.params).all()
    t = plain.x
    assert_allclose(model.mcf(t, [1.0]), plain.mcf(t), rtol=1e-10)
    # The variances differ in the form of the censoring term (Fine and
    # Gray's Nelson-Aalen form here, a product limit there), by terms
    # that vanish with the numbers at risk.
    t = np.quantile(plain.x, [0.2, 0.5, 0.8])
    ours, theirs = (
        np.log(cb[:, 1] / cb[:, 0])
        for cb in (model.mcf_cb(t, [1.0]), np.asarray(plain.mcf_cb(t)))
    )
    assert_allclose(ours, theirs, rtol=0.01)


def test_everyone_followed_to_the_end():
    # No censoring: the weights are 1 throughout, every unit is in every
    # risk set, and exp(beta) is the ratio of the mean counts.
    d = _data(np.random.default_rng(56), 60, p=1, censor=False)
    model = GhoshLin.fit(**d)
    unit_z = d["Z"][d["c"] == 1, 0]
    counts = [
        np.sum((d["c"] == 0) & (d["Z"][:, 0] == g)) / np.sum(unit_z == g)
        for g in (0, 1)
    ]
    assert_allclose(np.exp(model.params), counts[1] / counts[0], rtol=1e-8)
    assert_allclose(model.mcf(model.last, [[0.0], [1.0]]), counts, rtol=1e-8)
    # The influence of a unit on a log mean count is (its count less the
    # mean) / (units x mean): the delta method on two sample means.
    var = 0.0
    for g in (0, 1):
        mine = np.unique(d["i"][d["Z"][:, 0] == g])
        n = np.array([np.sum((d["i"] == k) & (d["c"] == 0)) for k in mine])
        var += np.sum((n / n.mean() - 1) ** 2) / n.size**2
    assert_allclose(model.covariance(), [[var]], rtol=0.05)


def _without(d, k):
    keep = d["i"] != k
    return {name: v[keep] for name, v in d.items()}


def test_the_covariance_is_the_jackknifes():
    # Set beforehand: standard errors within 5%, of the coefficients and
    # of the log mean at the middle of the follow-up, with 300 units.
    units = 300
    d = _data(np.random.default_rng(5), units)
    model = GhoshLin.fit(**d)
    t, z = np.array([2.0, 5.0]), [1.0, 0.5]
    fits = [GhoshLin.fit(**_without(d, k)) for k in range(units)]
    drop = np.array([np.r_[f.params, np.log(f.mcf(t, z))] for f in fits])
    se = np.sqrt((units - 1) * drop.var(axis=0))
    assert_allclose(model.standard_errors(), se[:2], rtol=0.05)
    cb = model.mcf_cb(t, z)
    half = np.log(cb[:, 1] / cb[:, 0]) / 2 / 1.959963984540054
    assert_allclose(half, se[2:], rtol=0.05)


def test_the_censoring_term_is_in_the_covariance():
    # The influence with the weights held is another number: the term for
    # the estimated censoring distribution is not left out.
    from surpyval.univariate.competing_risks.regression import (
        repeated_events as re,
    )

    d = _data(np.random.default_rng(5), 300)
    model = GhoshLin.fit(**d)
    h, fit = model._histories, model._solution
    part = re._risk(h)
    Z = h.Z - h.Z.mean(axis=0)
    whole = re._score_influence(h, part, Z, fit.beta)[0]
    # (without ends of observation there is no term)
    at = part.rows
    n = np.ones(at.size)
    risk, _, dH, mean, held = re._event_residuals(
        Z[at], fit.beta, part.sets, n, None, np.zeros(at.size, bool), h.end[at]
    )
    own = np.zeros_like(held)
    own[at] = held
    k = np.searchsorted(part.sets.times, h.event_time)
    np.add.at(own, h.event_unit, Z[h.event_unit] - mean[k])
    assert np.abs(whole - own).max() > 0.05
    # It is the derivative of the score in the censoring distribution:
    # it sums to 0 over the units, as own does at the solution.
    assert_allclose((whole - own).sum(axis=0), 0.0, atol=1e-8)
    assert_allclose(own.sum(axis=0), 0.0, atol=1e-5)


def test_recovers_the_truth():
    # 4000 units; set before the fit: within 4 standard errors, and the
    # baseline within 4 of its own.
    rng = np.random.default_rng(57)
    model = GhoshLin.fit(**sims.draw(rng, sims.covariates(rng, 4000)))
    se = model.standard_errors()
    assert np.all(np.abs(model.params - sims.BETA) < 4 * se)
    t, z = np.array([1.0, 3.0, 5.0]), np.array([1.0, 0.5])
    truth = sims.R0 * t * np.exp(z @ sims.BETA)
    cb = model.mcf_cb(t, z)
    half = np.log(cb[:, 1] / cb[:, 0]) / 2 / 1.96
    assert np.all(np.abs(np.log(model.mcf(t, z) / truth)) < 4 * half)
    # Treating the terminal event as the end of observation estimates
    # another ratio, that of the rates while units live.
    d = sims.draw(rng, sims.covariates(rng, 4000))
    del d["terminal"]
    rates = AndersenGill.fit(**d, tie_method="breslow")
    assert np.abs(rates.params - sims.BETA)[0] > 4 * se[0]


def test_centre_and_scale_of_the_covariates():
    d = _data(np.random.default_rng(58), 60)
    model = GhoshLin.fit(**d)
    moved = GhoshLin.fit(**{**d, "Z": d["Z"] * [1.0, 100.0] + 3.0})
    assert_allclose(moved.params * [1.0, 100.0], model.params, rtol=1e-7)
    centred = GhoshLin.fit(**d, center=True)
    assert_allclose(
        centred.center, d["Z"][d["c"] == 1].mean(axis=0), rtol=1e-12
    )
    t, z = [2.0, 6.0], [1.0, 0.3]
    assert_allclose(centred.mcf(t, z), model.mcf(t, z), rtol=1e-9)
    assert_allclose(centred.mcf_cb(t, z), model.mcf_cb(t, z), rtol=1e-7)
    for m in (centred, model):
        assert_allclose(
            m.mcf_cb(t, z, method="bootstrap", n_boot=30, random_state=1),
            model.mcf_cb(t, z, method="bootstrap", n_boot=30, random_state=1),
            rtol=1e-6,
        )


def test_the_bootstrap_draws_whole_units():
    d = _data(np.random.default_rng(59), 40)
    model = GhoshLin.fit(**d)
    refits = model._bootstrap()
    rs = refits.resampling()
    drawn = rs.draw(np.random.default_rng(3))
    fit = rs.refit(drawn)
    rows = [np.flatnonzero(d["i"] == k) for k in drawn.drawn]
    again = {k: v[np.concatenate(rows)] for k, v in d.items()}
    again["i"] = np.repeat(np.arange(len(rows)), [r.size for r in rows])
    ref = GhoshLin.fit(**again)
    assert_allclose(fit.beta, ref.params, rtol=1e-7)
    for method in ("bootstrap", "bca"):
        lo, hi = model.param_cb(
            "coef_1", method=method, n_boot=60, random_state=2
        )
        assert lo < model.params[1] < hi
        cb = model.mcf_cb(
            [3.0, 100.0], [0, 0], method=method, n_boot=60, random_state=2
        )
        assert cb[0, 0] < model.mcf(3.0, [0, 0]) < cb[0, 1]
        assert np.isnan(cb[1]).all()


def test_entry_points_and_saving():
    d = _data(np.random.default_rng(60), 30)
    model = GhoshLin.fit(**d, unit="hour")
    df = pd.DataFrame({k: v for k, v in d.items() if k != "Z"})
    df["a"], df["b"] = d["Z"].T
    table = GhoshLin.fit_from_df(df, "x", ["a", "b"], "i", "c", "terminal")
    assert table.parameter_names == ["a", "b"]
    assert_allclose(table.params, model.params)
    ended = (d["c"] == 1) & (d["terminal"] == 1)
    df["flag"] = ended.astype(int)
    df["c"] = np.where(ended, 0, d["c"])
    by_a = GhoshLin.fit_from_df(df, "x", ["a", "b"], "i", "c", a_col="flag")
    assert by_a.parameter_names == ["a", "b"]
    assert_allclose(by_a.params, model.params)
    flags = dict(
        zip(d["i"][d["c"] == 1], d["terminal"][d["c"] == 1], strict=True)
    )
    assert_allclose(
        GhoshLin.fit(**{**d, "terminal": flags}).params, model.params
    )
    saved = json.loads(json.dumps(model.to_dict(), allow_nan=False))
    back = GhoshLinModel.from_dict(saved)
    assert isinstance(sp.serialisation.from_dict(saved), GhoshLinModel)
    assert repr(back) == repr(model) and back.unit == "hour"
    assert_allclose(back.mcf([2, 5], [1, 0]), model.mcf([2, 5], [1, 0]))
    assert_allclose(back.param_cb("coef_0"), model.param_cb("coef_0"))
    for call in (
        lambda: back.mcf_cb(2, [1, 0]),
        lambda: back.param_cb("coef_0", method="bootstrap"),
    ):
        with pytest.raises(ValueError, match="GhoshLin.fit"):
            call()
    copy = pickle.loads(pickle.dumps(model))
    assert_allclose(copy.mcf_cb(2, [1, 0]), model.mcf_cb(2, [1, 0]))


def test_outside_the_data():
    d = _data(np.random.default_rng(61), 30)
    model = GhoshLin.fit(**d)
    last = d["x"].max()
    out = model.mcf([-1, 0, last, last + 0.01, np.nan], [0, 0])
    assert_allclose(out[1], 0)
    assert np.isfinite(out[2])
    assert np.isnan(out[[0, 3, 4]]).all()
    assert np.isnan(model.mcf_cb([-1, last + 0.01], [0, 0])).all()
    assert_allclose(model.mcf_cb(0, [0, 0]), [0, 0])


def test_no_finite_estimate_is_refused():
    # Every unit of the second group has no event.
    d = _data(np.random.default_rng(62), 40, p=1)
    keep = (d["Z"][:, 0] == 0) | (d["c"] == 1)
    d = {k: v[keep] for k, v in d.items()}
    with pytest.raises(NoFiniteMaximumError, match="column.* 0 of Z.*lowest"):
        GhoshLin.fit(**d)
    # Fitted where that is asked for, as a bootstrap does
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = GhoshLin.fit(**d)
    assert model.maximum == "no finite maximum"
    assert np.isnan(model.standard_errors()).all()
    with pytest.raises(ValueError, match="finite estimate"):
        model.mcf_cb(3.0, [0])


def test_a_separation_by_time_is_seen():
    # The covariate orders the events of units that go on after them:
    # at each event the unit with the largest z of those at risk has it,
    # though every unit has events. Units leave (censored) in that order.
    x = [1, 2, 3, 4, 5, 6, 7]
    d = dict(
        x=x,
        Z=[4, 4, 3, 3, 2, 2, 1],
        i=[1, 1, 2, 2, 3, 3, 4],
        c=[0, 1, 0, 1, 0, 1, 1],
        terminal=dict.fromkeys([1, 2, 3, 4], 0),
    )
    with pytest.raises(NoFiniteMaximumError, match="highest value"):
        GhoshLin.fit(**d)
    # With the first unit's end a terminal event it stays at risk, and
    # the second event is not of the largest z any more.
    d["terminal"] = {1: 1, 2: 0, 3: 0, 4: 0}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert GhoshLin.fit(**d).maximum == "verified"


def test_refusals():
    x, i, c = [2, 5, 3, 4, 1, 6], [1, 1, 2, 2, 3, 3], [0, 1, 0, 1, 0, 1]
    good = dict(
        x=x, i=i, c=c, terminal=[0, 1, 0, 0, 0, 0], Z=[0, 0, 1, 1, 2, 2]
    )
    model = GhoshLin.fit(**good)
    for change, match in (
        ({"i": None}, "'i' is needed"),
        ({"terminal": None}, "'terminal' is needed.*AndersenGill"),
        ({"Z": [0, 1, 1, 1, 2, 2]}, "changes within 1 unit.*fit_tvc"),
        ({"Z": [0, 0, 1, 1, 2, np.nan]}, "missing or infinite"),
        ({"Z": [0, 0, 1]}, "one row of covariates per row of x"),
        ({"Z": np.zeros((6, 0))}, "use TerminalMCF"),
        ({"Z": list("aabbcc")}, "must be numbers"),
        ({"tl": [0, 0, 1.5, 1.5, 0, 0]}, "delayed entry.*JointFrailty"),
        ({"n": [2, 1, 1, 1, 1, 1]}, "repeat the row"),
    ):
        with pytest.raises(ValueError, match=match):
            GhoshLin.fit(**{**good, **change})
    # An entry before every time in the data changes no risk set
    # (one before 0 moves the origin, as TerminalMCF's)
    assert np.isnan(model.mcf(-1, [0]))
    early = GhoshLin.fit(**good, tl=-2.0)
    assert_allclose(early.params, model.params)
    assert np.isnan(early.mcf(-3, [0])) and early.mcf(-1, [0]) == 0
    with pytest.raises(ValueError, match="no recurrent events"):
        GhoshLin.fit([3, 4], [0, 1], i=[1, 2], c=[1, 1], terminal=[1, 0])
    for call in (model.param_cb, lambda n, **k: model.mcf_cb(3, [0], **k)):
        with pytest.raises(ValueError, match="no likelihood.*bootstrap"):
            call("coef_0", method="lr")
    with pytest.raises(ValueError, match="Unknown parameter"):
        model.param_cb("beta")
    data = sp.SurpyvalData(
        x=x, i=i, c=[0, 0, 0, 1, 0, 1], a=[0, 1, 0, 0, 0, 0]
    )
    with pytest.raises(ValueError, match="needs covariates.*TerminalMCF"):
        GhoshLin.fit(data)
    with pytest.raises(TypeError, match="one of the two"):
        GhoshLin.fit_from_df(pd.DataFrame(good), "x", "Z", "i", "c")


def test_the_bounds_of_the_mean_end_where_one_unit_alone_is_watched():
    """From the first event at which one unit alone is still under
    observation the bounds of the mean are NaN, with a warning, the
    bootstrap's too: before, the log-scale half width stayed at about .4
    while the mean rose five times on that unit's steps."""
    from surpyval.tests.recurrent.test_terminal_mcf import _one_watched_on

    d = _one_watched_on(1243, units=30)
    rng = np.random.default_rng(1244)
    Z = rng.normal(size=30)[d["i"]]
    model = GhoshLin.fit(d["x"], i=d["i"], c=d["c"], terminal=d["t"], Z=Z)
    lone = d["x"][(d["i"] == 0) & (d["c"] == 0) & (d["x"] > 10)].min()
    with pytest.warns(UserWarning, match="one unit alone"):
        bounds = model.mcf_cb([5.0, lone, 40.0], [0.0])
    assert np.isfinite(bounds[0]).all()
    assert np.isnan(bounds[1:]).all()
    with pytest.warns(UserWarning, match="one unit alone"):
        boot = model.mcf_cb(
            [40.0], [0.0], method="bootstrap", n_boot=30, random_state=1
        )
    assert np.isnan(boot).all()
