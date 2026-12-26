"""The MCF of recurrent events with a terminal event (``TerminalMCF``),
checked against independent computations: a unit-by-unit loop in exact
fractions, the plain MCF, the empirical mean, the inverse probability of
censoring form, the Aalen-Johansen incidence, derivatives in the units'
weights, the jackknife, and a simulation whose mean is known."""

import copy
import json
import pickle
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.recurrent import (
    JointFrailty,
    NonParametricCounting,
    TerminalMCF,
    mcf_diff,
)
from surpyval.recurrent.nonparametric import terminal_mcf as tm


def _histories(rng, units, late=False, censor=True, grid=None, p_end=1.0):
    """Units with a gamma frailty on both kinds of event, as the arrays
    ``fit`` takes. ``grid`` rounds the ages up to it, to make ties."""
    x, i, c, terminal, tl = [], [], [], [], []
    k = 0
    while k < units:
        u = rng.gamma(2.0, 0.5)
        death = 8.0 * (rng.exponential() / u) ** (1 / 1.3)
        stop = rng.uniform(3, 15) if censor else np.inf
        entry = rng.uniform(0, 4) if late else 0.0
        times = np.cumsum(rng.exponential(3.0 / u, size=60))
        if grid is not None:
            death, stop, entry = (
                np.ceil(v / grid) * grid if np.isfinite(v) else v
                for v in (death, stop, entry)
            )
            times = np.ceil(times / grid) * grid
        end = min(death, stop)
        if end <= entry:
            continue
        times = times[(times <= end) & (times > entry)]
        ended = int(death <= stop and rng.uniform() < p_end)
        x += [*times, end]
        i += [k] * (times.size + 1)
        c += [0] * times.size + [1]
        terminal += [0] * times.size + [ended]
        tl += [entry] * (times.size + 1)
        k += 1
    out = {
        key: np.asarray(v)
        for key, v in zip(
            ("x", "i", "c", "terminal"), (x, i, c, terminal), strict=True
        )
    }
    if late:
        out["tl"] = np.asarray(tl)
    return out


def _by_hand(d, exact=False):
    """The definition, one time at a time with a loop over the units."""
    num = Fraction if exact else float
    units = {}
    tl = d.get("tl", np.zeros(len(d["x"])))
    for x, i, c, t, e in zip(
        d["x"], d["i"], d["c"], d["terminal"], tl, strict=True
    ):
        u = units.setdefault(i, {"events": [], "entry": e})
        if c == 0:
            u["events"].append(x)
        else:
            u["end"], u["terminal"] = x, t
    s, mu, out = num(1), num(0), []
    for t in np.unique(d["x"]):
        at_risk = [u for u in units.values() if u["entry"] < t <= u["end"]]
        events = sum(u["events"].count(t) for u in at_risk)
        ended = sum(u["terminal"] == 1 and u["end"] == t for u in at_risk)
        mu += s * num(int(events)) / num(len(at_risk))
        s *= 1 - num(int(ended)) / num(len(at_risk))
        out.append((float(mu), float(s)))
    return np.array(out).T


def _without(d, unit):
    keep = d["i"] != unit
    return {k: v[keep] for k, v in d.items()}


CASES = [
    pytest.param(dict(units=25), id="continuous"),
    pytest.param(dict(units=25, grid=1.0), id="ties"),
    pytest.param(dict(units=40, late=True), id="entry"),
    pytest.param(dict(units=40, late=True, grid=1.0), id="entry,ties"),
]


@pytest.mark.parametrize("kw", CASES)
def test_estimate_is_the_definition(kw):
    d = _histories(np.random.default_rng(1), **kw)
    model = TerminalMCF.fit(**d)
    mu, s = _by_hand(d, exact=True)
    np.testing.assert_allclose(model.mcf(model.x), mu, rtol=1e-12)
    np.testing.assert_allclose(
        model.terminal_survival.sf(model.x), s, rtol=1e-12, atol=1e-15
    )


def test_ties_recurrent_then_terminal_then_censoring():
    # At 2: unit 1's event and its terminal event, unit 2's event and the
    # end of its observation. Both events count over the 3 at risk (survival
    # 1 before 2), the terminal event over the same 3; at 3 one is left.
    model = TerminalMCF.fit(
        [2, 2, 2, 2, 3, 3],
        i=[1, 1, 2, 2, 3, 3],
        c=[0, 1, 0, 1, 0, 1],
        terminal={1: 1, 2: 0, 3: 0},
    )
    np.testing.assert_allclose(model.mcf([2, 3]), [2 / 3, 2 / 3 + 2 / 3])
    np.testing.assert_allclose(model.terminal_survival.sf([2]), [2 / 3])


@pytest.mark.parametrize("kw", CASES)
def test_no_terminal_events_is_the_plain_mcf(kw):
    d = _histories(np.random.default_rng(2), p_end=0.0, **kw)
    assert not d["terminal"].any()
    model = TerminalMCF.fit(**d)
    plain = NonParametricCounting.fit(
        d["x"], i=d["i"], c=d["c"], tl=d.get("tl")
    )
    np.testing.assert_array_equal(model.x, plain.x)
    np.testing.assert_array_equal(model.mcf_hat, plain.mcf_hat)
    np.testing.assert_allclose(model.var, plain.var, rtol=1e-10, atol=1e-16)


def test_no_censoring_is_the_mean_count():
    d = _histories(np.random.default_rng(3), 30, censor=False)
    assert d["terminal"].sum() == 30
    model = TerminalMCF.fit(**d)
    events = d["c"] == 0
    counts = np.array(
        [
            [np.sum(d["x"][events & (d["i"] == k)] <= t) for t in model.x]
            for k in range(30)
        ]
    )
    np.testing.assert_allclose(
        model.mcf(model.x), counts.mean(axis=0), rtol=1e-12
    )
    # The variance is that of a mean of 30 counts.
    np.testing.assert_allclose(
        model.var, counts.var(axis=0) / 30, rtol=1e-10, atol=1e-16
    )


def test_inverse_probability_of_censoring_form():
    # Without ties or entries S(u-) / Y(u) = 1 / (n G(u-)), G the
    # Kaplan-Meier survival of the censoring: each event weighted by it.
    d = _histories(np.random.default_rng(4), 40)
    model = TerminalMCF.fit(**d)
    close = d["c"] == 1
    G = sp.KaplanMeier.fit(d["x"][close], c=d["terminal"][close])
    t = np.sort(d["x"][~close])
    before = np.array([G.sf(v - 1e-9) for v in t])
    np.testing.assert_allclose(
        model.mcf(t), np.cumsum(1 / before) / 40, rtol=1e-12
    )


@pytest.mark.parametrize("grid", [None, 1.0])
def test_one_event_that_ends_the_unit_is_the_aalen_johansen_incidence(grid):
    # Two terminal causes, "a" recorded as a recurrent event at the
    # terminal event: the mean number of "a" is the incidence of "a", and
    # both estimates put the same steps on it, whatever the censoring.
    rng = np.random.default_rng(5)
    x = np.minimum(rng.weibull(1.4, 60) * 10, rng.uniform(2, 14, 60))
    if grid is not None:
        x = np.ceil(x / grid) * grid
    e = rng.choice(["a", "b", ""], size=60, p=[0.4, 0.3, 0.3])
    unit = np.arange(60)
    a = e == "a"
    model = TerminalMCF.fit(
        np.r_[x[a], x],
        i=np.r_[unit[a], unit],
        c=np.r_[np.zeros(a.sum()), np.ones(60)],
        terminal=np.r_[np.zeros(a.sum()), e != ""],
    )
    cr = sp.CompetingRisks.fit(
        x, e=[v or None for v in e], c=(e == "").astype(int)
    )
    np.testing.assert_allclose(
        model.mcf(model.x), cr.cif(model.x, "a"), rtol=1e-12
    )


@pytest.mark.parametrize("together", [True, False])
def test_one_event_at_most_and_the_aalen_johansen_incidence(together):
    # A first event, then follow-up to the terminal event. The two
    # estimate the same mean, by different means: with every end of
    # observation at one time they agree exactly; with ends before the last
    # events the MCF also uses the follow-up after the event, and they
    # differ, by less than a standard error here.
    rng = np.random.default_rng(6)
    n = 300
    first, death = rng.exponential(6, n), rng.exponential(9, n)
    stop = np.full(n, 10.0) if together else rng.uniform(3, 15, n)
    end = np.minimum(death, stop)
    a = first < end
    unit = np.arange(n)
    model = TerminalMCF.fit(
        np.r_[first[a], end],
        i=np.r_[unit[a], unit],
        c=np.r_[np.zeros(a.sum()), np.ones(n)],
        terminal=np.r_[np.zeros(a.sum()), death <= stop],
    )
    cause = np.where(a, "event", np.where(death <= stop, "death", ""))
    cr = sp.CompetingRisks.fit(
        np.where(a, first, end),
        e=[v or None for v in cause],
        c=(cause == "").astype(int),
    )
    t = np.array([2.0, 5.0, 9.0])
    ours, incidence = model.mcf(t), cr.cif(t, "event")
    if together:
        np.testing.assert_allclose(ours, incidence, rtol=1e-12)
    else:
        se = np.sqrt(model.var[np.searchsorted(model.x, t, "right") - 1])
        assert np.all(np.abs(ours - incidence) < se)
        assert np.abs(ours - incidence).max() > 1e-6


@pytest.mark.parametrize("kw", CASES)
def test_influence_is_the_derivative_in_the_units_weight(kw):
    h = TerminalMCF.fit(**_histories(np.random.default_rng(7), **kw))
    h = h._histories
    psi = tm._influence(h, tm._estimate(h))
    step = 1e-6
    for k in range(h.n_units):
        up, down = np.ones(h.n_units), np.ones(h.n_units)
        up[k] += step
        down[k] -= step
        slope = (tm._estimate(h, up).mcf - tm._estimate(h, down).mcf) / (
            2 * step
        )
        np.testing.assert_allclose(psi[k], slope, atol=1e-8)
    np.testing.assert_allclose(psi.sum(axis=0), 0, atol=1e-12)


def test_variance_against_the_jackknife():
    # The infinitesimal jackknife and the delete-one jackknife agree to
    # order 1 / n; the terminal event's part of the influence matters here
    # (without it the variance is that of a known terminal survival).
    d = _histories(np.random.default_rng(8), 150)
    model = TerminalMCF.fit(**d)
    t = np.array([3.0, 6.0, 9.0, 12.0])
    refits = np.array(
        [TerminalMCF.fit(**_without(d, k)).mcf(t) for k in range(150)]
    )
    jack = 149 / 150 * ((refits - refits.mean(axis=0)) ** 2).sum(axis=0)
    var = model.var[np.searchsorted(model.x, t, "right") - 1]
    np.testing.assert_allclose(var, jack, rtol=0.05)


def test_variance_in_blocks_of_units(monkeypatch):
    d = _histories(np.random.default_rng(9), 40, late=True, grid=0.5)
    whole = TerminalMCF.fit(**d).var
    monkeypatch.setattr(tm, "_CELLS", 100)
    np.testing.assert_allclose(TerminalMCF.fit(**d).var, whole, rtol=1e-12)


def test_coverage_of_a_known_mean():
    # Fixed before the results were seen: 400 samples of 100 units, a
    # gamma frailty (variance 0.5) on both events, the terminal event at
    # rate 0.1 u, recurrences at rate 0.4 u, observation ending uniformly
    # over (5, 20). E[N(t)] = E[(0.4 / 0.1) (1 - exp(-0.1 u t))]
    # = 4 (1 - (1 + 0.05 t)^-2). A 95% interval's coverage over 400
    # samples has standard error 1.1%: three of them either side.
    rng = np.random.default_rng(20261223)
    t = np.array([5.0, 10.0, 15.0])
    truth = 4 * (1 - (1 + 0.05 * t) ** -2)
    hit, values, variances = np.zeros(3), [], []
    unadjusted = []
    for _ in range(400):
        u = rng.gamma(2.0, 0.5, 100)
        death = rng.exponential(1, 100) / (0.1 * u)
        stop = rng.uniform(5, 20, 100)
        end = np.minimum(death, stop)
        count = rng.poisson(0.4 * u * end)
        unit = np.repeat(np.arange(100), count)
        events = rng.uniform(0, end[unit])
        ends = np.r_[np.zeros(unit.size, int), np.ones(100, int)]
        rows = np.r_[events, end], np.r_[unit, np.arange(100)], ends
        model = TerminalMCF.fit(
            rows[0],
            i=rows[1],
            c=rows[2],
            terminal=np.r_[np.zeros(unit.size, int), death <= stop],
        )
        if model.x.max() < 15:
            pytest.fail("a sample with no follow-up to 15")
        bounds = model.mcf_cb(t)
        hit += (bounds.lower <= truth) & (truth <= bounds.upper)
        values.append(model.mcf(t))
        variances.append(model.var[np.searchsorted(model.x, t, "right") - 1])
        unadjusted.append(NonParametricCounting.fit(*rows).mcf(t))
    assert np.all(np.abs(hit / 400 - 0.95) < 0.033), hit / 400
    spread = np.std(values, axis=0, ddof=1)
    # The mean within four of its standard errors; the variance's mean
    # within 15% of the estimates' own (their spread has error 3.5%).
    assert np.all(np.abs(np.mean(values, 0) - truth) < 4 * spread / 20)
    np.testing.assert_allclose(
        np.mean(variances, axis=0), spread**2, rtol=0.15
    )
    # The plain MCF estimates something else: larger, by many errors.
    assert np.all((np.mean(unadjusted, 0) - truth)[1:] > 10 * spread[1:] / 20)


def test_agrees_with_the_joint_frailty_model_it_is_drawn_from():
    truth = JointFrailty.from_params(
        recurrent=(10.0, 1.2), terminal=(20.0, 1.5), theta=0.5, alpha=1.0
    )
    model = TerminalMCF.fit(**truth.random(2000, end=15.0, random_state=3))
    t = np.array([3.0, 8.0, 14.0])
    se = np.sqrt(model.var[np.searchsorted(model.x, t, "right") - 1])
    assert np.all(np.abs(model.mcf(t) - truth.mcf(t)) < 4 * se)


# --- bounds --------------------------------------------------------------


def test_wald_bounds_are_the_plain_mcfs_formulas():
    model = TerminalMCF.fit(**_histories(np.random.default_rng(10), 30))
    t = model.x[model.mcf_hat > 0][[2, 20]]
    m = model.mcf(t)
    se = np.sqrt(model.var[np.searchsorted(model.x, t)])
    z = 1.6448536269514722
    log = model.mcf_cb(t, alpha_ci=0.1)
    np.testing.assert_allclose(log.lower, m * np.exp(-z * se / m))
    np.testing.assert_allclose(log.upper, m * np.exp(z * se / m))
    plain = model.mcf_cb(t, alpha_ci=0.05, bound="upper", bound_type="plain")
    np.testing.assert_allclose(plain, m + z * se)


def test_bootstrap_refits_each_resample():
    d = _histories(np.random.default_rng(11), 25, late=True)
    model = TerminalMCF.fit(**d)
    h = model._histories
    # One resample, against the fit of its units written out.
    drawn = np.random.default_rng(0).integers(0, 25, 25)

    class One:
        pass

    One.drawn = drawn
    got = tm._resampled(h, One)
    rows = [np.flatnonzero(d["i"] == k) for k in drawn]
    copies = np.repeat(np.arange(25), [r.size for r in rows])
    picked = {k: v[np.concatenate(rows)] for k, v in d.items()}
    ref = TerminalMCF.fit(**{**picked, "i": copies})
    np.testing.assert_array_equal(got.x, ref.x)
    np.testing.assert_allclose(got.mcf_hat, ref.mcf_hat, rtol=1e-12)

    a = model.mcf_cb([5, 9], method="bootstrap", n_boot=200, random_state=1)
    b = model.mcf_cb([5, 9], method="bootstrap", n_boot=200, random_state=1)
    np.testing.assert_array_equal(a, b)
    wald = model.mcf_cb([5, 9])
    assert np.all((a.upper > wald.lower) & (a.lower < wald.upper))


def test_likelihood_ratio_and_restored_bootstrap_are_refused():
    model = TerminalMCF.fit(**_histories(np.random.default_rng(12), 10))
    with pytest.raises(ValueError, match="likelihood"):
        model.mcf_cb(3, method="lr")
    back = TerminalMCF.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="does not carry.*wald"):
        back.mcf_cb(3, method="bootstrap")


# --- the data ------------------------------------------------------------


@pytest.mark.parametrize("kw", CASES)
def test_data_gives_the_fit_back(kw):
    d = _histories(np.random.default_rng(13), **kw)
    model = TerminalMCF.fit(**d, unit="hour")
    again = TerminalMCF.fit(model.data)
    np.testing.assert_array_equal(model.x, again.x)
    np.testing.assert_array_equal(model.mcf_hat, again.mcf_hat)
    np.testing.assert_array_equal(model.var, again.var)
    assert again.notes == ()


def test_the_ways_to_give_the_data_agree():
    d = _histories(np.random.default_rng(14), 12, late=True)
    d["i"] = np.array([f"u{k:02d}" for k in d["i"]])
    model = TerminalMCF.fit(**d)
    flags = {
        k: int(d["terminal"][d["i"] == k].max()) for k in np.unique(d["i"])
    }
    by_dict = TerminalMCF.fit(**{**d, "terminal": flags})
    shuffled = np.random.default_rng(0).permutation(d["x"].size)
    frame = pd.DataFrame(d).iloc[shuffled]
    table = TerminalMCF.fit_from_df(
        frame, "x", "i", "c", "terminal", tl_col="tl"
    )
    ended = (frame.c == 1) & (frame.terminal == 1)
    frame = frame.assign(a=ended.astype(int), c=np.where(ended, 0, frame.c))
    by_a = TerminalMCF.fit_from_df(
        frame, "x", "i", "c", a_col="a", tl_col="tl"
    )
    for other in (by_dict, table, by_a):
        np.testing.assert_array_equal(other.mcf_hat, model.mcf_hat)
        np.testing.assert_array_equal(other.var, model.var)


def test_an_inferred_terminal_event_is_noted():
    data = sp.SurpyvalData(x=[2, 5, 3, 9], c=[0, 0, 0, 1], i=[1, 1, 2, 2])
    model = TerminalMCF.fit(data)
    assert model.data.a.tolist() == [0, 1, 0, 0]
    assert "the MCF with a terminal event fits it" in model.notes[0]
    assert "a was not given" in repr(model)


def test_refusals():
    x, i, c = [2, 5, 3, 8], [1, 1, 2, 2], [0, 1, 0, 1]
    fit = TerminalMCF.fit
    with pytest.raises(ValueError, match="'terminal' is needed"):
        fit(x, i=i, c=c)
    with pytest.raises(ValueError, match="'i' is needed"):
        fit(x, c=c, terminal=[0, 1, 0, 0])
    with pytest.raises(ValueError, match="'c' is needed"):
        fit(x, i=i, terminal=[0, 1, 0, 0])
    with pytest.raises(ValueError, match="recurrent-event rows"):
        fit(x, i=i, c=c, terminal=[1, 1, 0, 0])
    with pytest.raises(ValueError, match="exactly one row with c=1"):
        fit(x, i=i, c=[0, 0, 0, 1], terminal=[0, 0, 0, 1])
    with pytest.raises(ValueError, match="'terminal' must be 0 or 1"):
        fit(x, i=i, c=c, terminal=[0, 2, 0, 0])
    with pytest.raises(ValueError, match=r"no entry for units \[2\]"):
        fit(x, i=i, c=c, terminal={1: 1})
    with pytest.raises(ValueError, match="repeat the row"):
        fit(x, i=i, c=c, terminal=[0, 1, 0, 0], n=[2, 1, 1, 1])
    with pytest.raises(ValueError, match="left-censored"):
        fit(x, i=i, c=[-1, 1, 0, 1], terminal=[0, 1, 0, 0])
    with pytest.raises(ValueError, match="one time per row"):
        fit([[v, v] for v in x], i=i, c=c, terminal=[0, 1, 0, 0])
    with pytest.raises(TypeError, match="one of the two"):
        TerminalMCF.fit_from_df(pd.DataFrame({"x": x}), "x", "x", "x")
    data = sp.SurpyvalData(x=x, i=i, c=[0, 0, 0, 1], Z=[[1.0]] * 4)
    with pytest.raises(ValueError, match="covariates.*JointFrailty"):
        fit(data)
    with pytest.raises(TypeError, match="leave out 'terminal'"):
        fit(data, terminal=[0, 1, 0, 0])
    model = fit(x, i=i, c=c, terminal=[0, 1, 0, 0])
    plain = NonParametricCounting.fit(x, i=i, c=c)
    for pair in ((model, plain), (plain, model)):
        with pytest.raises(TypeError, match="same kind of estimate"):
            mcf_diff(*pair)


def test_survival_at_zero_with_later_entries_warns():
    # Unit 1 is alone at risk at its terminal event at 2; units 2 and 3
    # enter at 4.
    with pytest.warns(UserWarning, match=r"falls to 0 at x = 2.*2 unit"):
        model = TerminalMCF.fit(
            [1, 2, 6, 8, 7, 9],
            i=[1, 1, 2, 2, 3, 3],
            c=[0, 1, 0, 1, 0, 1],
            terminal={1: 1, 2: 0, 3: 1},
            tl=[0, 0, 4, 4, 4, 4],
        )
    np.testing.assert_array_equal(model.mcf([1, 9]), [1, 1])


# --- the model -------------------------------------------------------------


def test_saved_pickled_and_copied():
    d = _histories(np.random.default_rng(15), 20)
    model = TerminalMCF.fit(**d, unit="hour").set_support(-1, 50)
    text = json.dumps(model.to_dict(), allow_nan=False)
    back = sp.from_dict(json.loads(text))
    assert isinstance(back, TerminalMCF) and back.data is None
    q = [-2, 0, 3, 8, 40, 60]
    for other in (back, pickle.loads(pickle.dumps(model)), copy.copy(model)):
        np.testing.assert_array_equal(other.mcf(q), model.mcf(q))
        np.testing.assert_array_equal(other.mcf_cb(q), model.mcf_cb(q))
        np.testing.assert_array_equal(
            other.terminal_survival.cb([3, 8]),
            model.terminal_survival.cb([3, 8]),
        )
        assert other.terminal_survival.unit == "hour"
    assert "Data" in repr(model) and "Data" not in repr(back)


def test_plot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    model = TerminalMCF.fit(
        **_histories(np.random.default_rng(16), 15), unit="hour"
    )
    _, ax = plt.subplots()
    assert model.plot(ax=ax) is ax
    assert "hour" in ax.get_xlabel()
    np.testing.assert_allclose(
        ax.get_lines()[0].get_ydata()[1:], model.mcf_hat
    )
    plt.close("all")


def _one_watched_on(seed, units=10):
    """``units`` units watched to 10, the terminal event ending some; the
    first watched on to 50, alone from 10."""
    rng = np.random.default_rng(seed)
    x, i, c, terminal = [], [], [], []
    for unit in range(units):
        end = 50.0 if unit == 0 else 10.0
        events = np.sort(rng.uniform(0, end, rng.poisson(0.4 * end)))
        x += [*events, end]
        i += [unit] * (events.size + 1)
        c += [0] * events.size + [1]
        terminal += [0] * events.size + [int(unit > 0 and rng.random() < 0.3)]
    return {k: np.asarray(v) for k, v in zip("xict", (x, i, c, terminal))}


def test_the_bounds_end_where_one_unit_alone_is_watched():
    """From the first recurrent event at which one unit alone is at risk
    its steps tell nothing of how the units differ: the bounds are NaN
    from there, with a warning, as the MCF's."""
    d = _one_watched_on(1242)
    model = TerminalMCF.fit(d["x"], i=d["i"], c=d["c"], terminal=d["t"])
    assert 10 < model.lone_from < 50
    late = model.lone_from + 1.0
    with pytest.warns(UserWarning, match="one item alone"):
        bounds = model.mcf_cb([5.0, late])
    assert np.isfinite(bounds[0]).all() and np.isnan(bounds[1]).all()
    again = TerminalMCF.from_dict(model.to_dict())
    assert again.lone_from == model.lone_from
