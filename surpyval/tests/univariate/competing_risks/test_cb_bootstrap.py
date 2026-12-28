"""``CompetingRisks.cb`` and ``rmtl`` with ``method='bootstrap'`` (#1637):
the case bootstrap of the Aalen-Johansen estimate.

The refits are checked by hand against the public ``fit`` of the rows
each resample draws, on the same stream of random numbers; the ideal
bootstrap against R is in ``surpyval/tests/reference/test_aj_bootstrap.py``.
"""

import warnings

import numpy as np
import pytest

from surpyval import CompetingRisks, KaplanMeier, NelsonAalen
from surpyval.utils.linalg import bootstrap_quantile
from surpyval.utils.no_maximum import BootstrapRefitWarning
from surpyval.utils.weights import WeightedRefusal

X = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
E = ["a", "b", "a", None, "a", "b", "a", None, "b", "a", None, "b"]
TL = [0, 0, 0.5, 0, 1, 0, 2, 0, 0, 3, 0, 0]
Q = np.array([0.5, 2.5, 6.0, 9.5])


def _hand_draws(model, value, seed, n_boot, x=X, e=E, tl=None):
    """The engine's resamples, drawn on the same stream (a multinomial
    of the units over the rows), each refitted by the public ``fit`` of
    the rows drawn, and ``value`` of the refit."""
    rs = model._resampling()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_boot):
        rows = rs.draw(rng).drawn
        refit = CompetingRisks.fit(
            np.asarray(x, float)[rows],
            np.asarray(e, dtype=object)[rows],
            tl=None if tl is None else np.asarray(tl, float)[rows],
            how=model.how,
        )
        out.append(value(refit))
    return np.array(out, dtype=float)


def _percentile(draws, alpha_ci):
    return np.stack(
        [
            bootstrap_quantile(draws, alpha_ci / 2, nan_skip=True),
            bootstrap_quantile(draws, 1 - alpha_ci / 2, nan_skip=True),
        ],
        axis=-1,
    )


def _settled(r, d):
    """No unit left event-free at the end: the product-limit survival
    reaches 0."""
    return np.prod(1.0 - np.asarray(d) / np.asarray(r)) <= 1e-12


def _within_data(refit, q, f):
    """``f`` of a refit at ``q``: NaN past its last time, unless no unit
    was left event-free there."""
    if _settled(refit.r, refit.d):
        return f(refit, q)
    return np.where(q > refit.x[-1], np.nan, f(refit, q))


def _cif(refit, q, event):
    """A refit's incidence of ``event``: 0 where the resample has none of
    it (the model's causes are the bootstrap's; ``fit`` of the rows alone
    does not know the cause)."""
    if event not in refit.event_idx_map:
        return np.zeros(np.shape(q))
    return refit.cif(q, event)


@pytest.mark.parametrize("tl", [None, TL])
def test_cif_bootstrap_is_the_hand_refits_percentiles(tl):
    model = CompetingRisks.fit(X, E, tl=tl)
    draws = _hand_draws(
        model,
        lambda m: _within_data(m, Q, lambda m, q: _cif(m, q, "a")),
        seed=5,
        n_boot=60,
        tl=tl,
    )
    got = model.cb(Q, "a", method="bootstrap", n_boot=60, random_state=5)
    np.testing.assert_allclose(got, _percentile(draws, 0.05), rtol=1e-13)


@pytest.mark.parametrize("on", ["sf", "ff", "Hf"])
@pytest.mark.parametrize("event", [None, "b"])
@pytest.mark.parametrize("how", ["Nelson-Aalen", "Kaplan-Meier"])
def test_single_event_bootstrap_is_the_hand_refits_percentiles(on, event, how):
    # The all-cause (or net) curve of each refit by the fitted ``how``:
    # the single-event estimate of the drawn rows, the other causes
    # censored.
    model = CompetingRisks.fit(X, E, how=how)
    fitter = KaplanMeier if how == "Kaplan-Meier" else NelsonAalen
    q = Q[1:]

    def value(refit):
        cens = np.array(
            [
                0 if (ev is not None and (event is None or ev == event)) else 1
                for ev in refit_e[0]
            ]
        )
        single = fitter.fit(refit_x[0], c=cens)
        v = {"sf": single.sf, "ff": single.ff, "Hf": single.Hf}[on](q)
        if _settled(single.r, single.d):
            # (the single-event fit's own value past its last time)
            last = single.x[-1]
            at_last = {"sf": single.sf, "ff": single.ff, "Hf": single.Hf}[on](
                last
            )
            return np.where(q > last, at_last, v)
        return np.where(q > refit.x[-1], np.nan, v)

    rs = model._resampling()
    rng = np.random.default_rng(2)
    draws = []
    for _ in range(40):
        rows = rs.draw(rng).drawn
        refit_x = [np.asarray(X, float)[rows]]
        refit_e = [np.asarray(E, dtype=object)[rows]]
        draws.append(value(CompetingRisks.fit(refit_x[0], refit_e[0])))
    got = model.cb(
        q, event, on=on, method="bootstrap", n_boot=40, random_state=2
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = _percentile(np.array(draws), 0.05)
    np.testing.assert_allclose(got, want, rtol=1e-12)


def test_one_sided_bounds_are_the_levels_at_alpha():
    model = CompetingRisks.fit(X, E)
    kw = dict(method="bootstrap", n_boot=50, random_state=3)
    two = model.cb(Q[1:3], "a", alpha_ci=0.2, **kw)
    lower = model.cb(Q[1:3], "a", alpha_ci=0.1, bound="lower", **kw)
    upper = model.cb(Q[1:3], "a", alpha_ci=0.1, bound="upper", **kw)
    np.testing.assert_array_equal(lower, two[:, 0])
    np.testing.assert_array_equal(upper, two[:, 1])


def test_before_the_first_time_and_past_the_last():
    model = CompetingRisks.fit(X, E)
    with pytest.warns(UserWarning, match="past"):
        got = model.cb(
            [0.5, 13.0], "a", method="bootstrap", n_boot=20, random_state=1
        )
    np.testing.assert_array_equal(got[0], [0.0, 0.0])
    assert np.all(np.isnan(got[1]))
    # With a support the bounds at the last time are carried to its end.
    model.set_support(0, 20)
    got = model.cb(
        [12.0, 13.0], "a", method="bootstrap", n_boot=20, random_state=1
    )
    np.testing.assert_array_equal(got[0], got[1])
    sf = model.cb(0.5, on="sf", method="bootstrap", n_boot=20, random_state=1)
    np.testing.assert_array_equal(sf, [1.0, 1.0])


def test_a_refit_past_its_last_time_is_left_out_of_that_time():
    # Unit 12 (the last, cause b) is not in about a third of the
    # resamples: their incidence at 12 is not estimated, so the interval
    # there is from the others only.
    model = CompetingRisks.fit(X, E)
    draws = _hand_draws(
        model,
        lambda m: _within_data(
            m, np.array([12.0]), lambda m, q: _cif(m, q, "b")
        ),
        seed=9,
        n_boot=80,
    )
    missing = int(np.isnan(draws).sum())
    assert 10 < missing < 50
    got = model.cb(12.0, "b", method="bootstrap", n_boot=80, random_state=9)
    np.testing.assert_allclose(got, _percentile(draws, 0.05)[0], rtol=1e-13)


def test_rmtl_bootstrap_is_the_hand_refits_percentiles():
    model = CompetingRisks.fit(X, E)
    res = model.rmtl("a", tau=6, method="bootstrap", n_boot=50, random_state=4)
    wald = model.rmtl("a", tau=6)
    assert res["rmtl"] == wald["rmtl"] and res["se"] == wald["se"]
    draws = _hand_draws(
        model,
        lambda m: m.rmtl("a", tau=6)["rmtl"] if "a" in m.event_idx_map else 0,
        seed=4,
        n_boot=50,
    )
    np.testing.assert_allclose(
        [res["lower"], res["upper"]], _percentile(draws, 0.05), rtol=1e-13
    )


def test_rmtl_bootstrap_refuses_tau_at_or_past_the_last_time():
    model = CompetingRisks.fit(X, E)
    for tau in (None, 12, 13):
        with pytest.raises(ValueError, match="strictly") as info:
            model.rmtl("a", tau=tau, method="bootstrap", n_boot=20)
        message = str(info.value)
        assert "largest observed time, 12" in message
        assert "method='wald'" in message and "survRM2" in message
    # Past the data with units still event-free (where the Wald refuses
    # too), the bootstrap's own refusal is the one given, so that its
    # advice is one that works for it.
    censored = CompetingRisks.fit([1, 2, 3, 4, 5], ["a", "b", "a", None, None])
    with pytest.raises(ValueError, match="strictly inside the data, below 5"):
        censored.rmtl("a", tau=6, method="bootstrap")


def test_a_resample_settled_before_its_last_time_is_kept():
    # Every unit fails: a resample without unit 5 ends at 4 or before with
    # no one left event-free, so its incidence at 4.5 is settled and it is
    # kept (it is not missing).
    x, e = [1, 2, 3, 4, 5], ["a", "b", "a", "b", "a"]
    model = CompetingRisks.fit(x, e)
    draws = _hand_draws(
        model,
        lambda m: _within_data(
            m, np.array([4.5]), lambda m, q: _cif(m, q, "a")
        ),
        seed=3,
        n_boot=60,
        x=x,
        e=e,
    )
    assert not np.any(np.isnan(draws))
    got = model.cb(4.5, "a", method="bootstrap", n_boot=60, random_state=3)
    np.testing.assert_allclose(got, _percentile(draws, 0.05)[0], rtol=1e-13)


def test_a_row_of_count_n_is_n_units():
    # The units are drawn one by one, so a row of count 2 and the same
    # row twice give the same resamples on the same seed.
    model = CompetingRisks.fit(
        [1, 2, 3, 4], ["a", "b", None, "a"], n=[2, 1, 1, 3]
    )
    rows = CompetingRisks.fit(
        [1, 1, 2, 3, 4, 4, 4], ["a", "a", "b", None, "a", "a", "a"]
    )
    kw = dict(method="bootstrap", n_boot=40, random_state=2)
    np.testing.assert_array_equal(
        model.cb([1.5, 3.5], "a", **kw), rows.cb([1.5, 3.5], "a", **kw)
    )


def test_rmtl_resamples_short_of_tau_are_left_out_and_counted():
    # tau = 11.5, inside the data: a resample without units 12 (cause b)
    # ends at 11, a censoring, with units still event-free, so rmtl
    # refuses it, and it is left out and counted.
    model = CompetingRisks.fit(X, E)

    def value(refit):
        if "a" not in refit.event_idx_map:
            return 0.0
        try:
            return refit.rmtl("a", tau=11.5)["rmtl"]
        except ValueError:
            return np.nan

    draws = _hand_draws(model, value, seed=8, n_boot=60)
    short = int(np.isnan(draws).sum())
    assert short > 0
    with pytest.warns(BootstrapRefitWarning) as caught:
        res = model.rmtl(
            "a", tau=11.5, method="bootstrap", n_boot=60, random_state=8
        )
    message = str(caught[0].message)
    assert f"{short} of the 60 resamples stop short of tau = 11.5" in message
    assert f"from the other {60 - short}" in message
    assert "Use a smaller tau, or method='wald'" in message
    assert caught[0].message.failed == short
    np.testing.assert_allclose(
        [res["lower"], res["upper"]],
        _percentile(draws[~np.isnan(draws)], 0.05),
        rtol=1e-13,
    )


def test_rmtl_at_an_interior_tau_leaves_none_out_on_pbc():
    # The rate at a typical interior tau, on realistic data: none of 200
    # resamples of the PBC trial stops short of 10 years.
    from surpyval.datasets import load_pbc2

    df = load_pbc2().drop_duplicates("id")
    e = np.where(df["status"] == "alive", None, df["status"]).astype(object)
    model = CompetingRisks.fit(df["years"].values, e)
    with warnings.catch_warnings():
        warnings.simplefilter("error", BootstrapRefitWarning)
        res = model.rmtl(
            "dead", tau=10.0, method="bootstrap", n_boot=200, random_state=1
        )
    assert res["lower"] < res["rmtl"] < res["upper"]


def test_the_seed_repeats_the_bounds():
    model = CompetingRisks.fit(X, E)
    kw = dict(method="bootstrap", n_boot=30)
    a = model.cb(Q, "a", random_state=np.random.default_rng(1), **kw)
    b = model.cb(Q, "a", random_state=1, **kw)
    np.testing.assert_array_equal(a, b)


# -- refusals -----------------------------------------------------------------


def test_lr_is_refused():
    model = CompetingRisks.fit(X, E)
    for call in (
        lambda: model.cb(Q, "a", method="lr"),
        lambda: model.rmtl("a", tau=6, method="lr"),
    ):
        with pytest.raises(ValueError, match="no likelihood-ratio bound"):
            call()


def test_bootstrap_options_without_the_bootstrap_are_refused():
    model = CompetingRisks.fit(X, E)
    with pytest.raises(ValueError, match="pass method='bootstrap'"):
        model.cb(Q, "a", n_boot=100)
    with pytest.raises(ValueError, match="random_state is for"):
        model.cb(Q, "a", random_state=1)
    with pytest.raises(ValueError, match="n_boot and random_state are"):
        model.rmtl("a", tau=6, n_boot=5, random_state=3)


@pytest.mark.parametrize("n_boot", [1, 2.5, True])
def test_bad_n_boot_is_refused(n_boot):
    model = CompetingRisks.fit(X, E)
    with pytest.raises(ValueError, match="'n_boot' must be"):
        model.cb(Q, "a", method="bootstrap", n_boot=n_boot)


def test_weighted_model_refuses_the_bootstrap_naming_wald():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the few effective units
        model = CompetingRisks.fit(X, E, w=np.linspace(1, 2, len(X)))
    with pytest.raises(WeightedRefusal, match="method='wald'"):
        model.cb(Q, "a", method="bootstrap")
    # (the time lost has no Wald bound with weights either)
    with pytest.raises(WeightedRefusal, match="pseudo_cif"):
        model.rmtl("a", tau=6, method="bootstrap")
    # The default (None) is the Wald bound, which a weighted fit has.
    assert model.cb(Q, "a", method=None).shape == (Q.size, 2)


def test_restored_model_refuses_the_bootstrap_naming_wald():
    model = CompetingRisks.from_dict(CompetingRisks.fit(X, E).to_dict())
    with pytest.raises(ValueError, match="does not carry") as info:
        model.cb(Q, "a", method="bootstrap")
    assert "Use method='wald' (the default), or refit the model" in str(
        info.value
    )
    with pytest.raises(ValueError, match="does not carry"):
        model.rmtl("a", tau=6, method="bootstrap")


def test_a_time_more_than_half_the_refits_miss_is_refused(monkeypatch):
    # The engine's past-half rule (#1752), on resamples given, not drawn:
    # 4 of 7 leave out unit 12 (the last, cause b), so have no value at
    # 12, more than half: its bound is refused (nan). At 6 every refit
    # has a value, and its bound is the hand refits' percentiles.
    from surpyval.tests._helpers import script_resamples, without

    model = CompetingRisks.fit(X, E)
    q = np.array([6.0, 12.0])
    resamples = without(11, len(X), n_with=3, n_without=4)
    script_resamples(monkeypatch, resamples)
    draws = _hand_draws(
        model,
        lambda m: _within_data(m, q, lambda m, q: _cif(m, q, "b")),
        seed=0,
        n_boot=7,
    )
    np.testing.assert_array_equal(np.isnan(draws).sum(axis=0), [0, 4])
    script_resamples(monkeypatch, resamples)
    with pytest.warns(
        BootstrapRefitWarning, match=r"index 1 \(4 of 7\).*Use method='wald'"
    ):
        got = model.cb(q, "b", method="bootstrap", n_boot=7, random_state=0)
    assert np.all(np.isnan(got[1]))
    np.testing.assert_allclose(got[0], _percentile(draws, 0.05)[0], rtol=1e-13)


def test_exactly_half_the_refits_missing_a_time_is_kept(monkeypatch):
    # The other side of the past-half rule (#1752): 4 of 8 resamples leave
    # out unit 12, exactly half, so the bound at 12 is kept, read from the
    # other 4 hand refits, with no refusal.
    from surpyval.tests._helpers import script_resamples, without

    model = CompetingRisks.fit(X, E)
    q = np.array([12.0])
    resamples = without(11, len(X), n_with=4, n_without=4)
    script_resamples(monkeypatch, resamples)
    draws = _hand_draws(
        model,
        lambda m: _within_data(m, q, lambda m, q: _cif(m, q, "b")),
        seed=0,
        n_boot=8,
    )
    assert int(np.isnan(draws).sum()) == 4
    script_resamples(monkeypatch, resamples)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        got = model.cb(q, "b", method="bootstrap", n_boot=8, random_state=0)
    assert not [w for w in caught if "refused" in str(w.message)]
    np.testing.assert_allclose(got, _percentile(draws, 0.05), rtol=1e-13)


@pytest.mark.parametrize("n_short, refused", [(4, False), (5, True)])
def test_rmtl_past_half_short_of_tau_is_refused(monkeypatch, n_short, refused):
    # The engine's past-half rule (#1752) under the residual rule, on
    # resamples given, not drawn: a resample without unit 12 ends at 11
    # with units still event-free, short of tau = 11.5. Exactly half of 8
    # short is kept (left out and counted, as before); one more is
    # refused (nan), suggesting a smaller tau.
    from surpyval.tests._helpers import script_resamples, without
    from surpyval.utils.no_maximum import BootstrapRefitWarning

    model = CompetingRisks.fit(X, E)
    resamples = without(11, len(X), n_with=8 - n_short, n_without=n_short)
    # (one that is not the data again: refits all of one resample have no
    # spread, #2505)
    resamples[-1] = np.where(np.arange(len(X)) == 2, 1, np.arange(len(X)))
    script_resamples(monkeypatch, resamples)
    with pytest.warns(BootstrapRefitWarning) as caught:
        res = model.rmtl(
            "a", tau=11.5, method="bootstrap", n_boot=8, random_state=0
        )
    messages = [str(w.message) for w in caught]
    refusal = [m for m in messages if "refused (nan)" in m]
    if refused:
        assert np.isnan([res["lower"], res["upper"]]).all()
        assert len(refusal) == 1
        assert "time lost to tau = 11.5" in refusal[0]
        assert "5 of the 8 kept refits" in refusal[0]
        assert "a smaller tau, or method='wald'" in refusal[0]
    else:
        assert np.isfinite([res["lower"], res["upper"]]).all()
        assert not refusal
        assert any("4 of the 8 resamples stop short" in m for m in messages)


def test_rmtl_of_one_resample_has_no_bound(monkeypatch):
    # 4 of 8 resamples stop short of tau, and the others are the data
    from surpyval.tests._helpers import script_resamples, without

    model = CompetingRisks.fit(X, E)
    script_resamples(monkeypatch, without(11, len(X), n_with=4, n_without=4))
    with pytest.warns(UserWarning, match="one and the same") as caught:
        res = model.rmtl(
            "a", tau=11.5, method="bootstrap", n_boot=8, random_state=0
        )
    assert np.isnan([res["lower"], res["upper"]]).all()
    assert len(caught) == 1
    assert "Use a smaller tau, or method='wald'" in str(caught[0].message)


def test_rmtl_names_why_other_refits_failed(monkeypatch):
    # (#1750) Of 8 given resamples, 2 stop short of tau and one other
    # refit raises: the warning counts the short ones apart and names the
    # other's cause.
    from surpyval.tests._helpers import script_resamples, without
    from surpyval.univariate.competing_risks.nonparametric import (
        competing_risks as module,
    )
    from surpyval.utils.no_maximum import BootstrapRefitWarning

    real = module.aalen_johansen_rmtl
    calls = {"n": 0}

    def once_singular(*args, **kwargs):
        calls["n"] += 1
        # (the first call is the model's own estimate; the second a refit)
        if calls["n"] == 2:
            raise np.linalg.LinAlgError("singular matrix")
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "aalen_johansen_rmtl", once_singular)
    model = CompetingRisks.fit(X, E)
    resamples = without(11, len(X), n_with=6, n_without=2)
    # (one that is not the data again, as above)
    resamples[-1] = np.where(np.arange(len(X)) == 2, 1, np.arange(len(X)))
    script_resamples(monkeypatch, resamples)
    with pytest.warns(BootstrapRefitWarning) as caught:
        model.rmtl("a", tau=11.5, method="bootstrap", n_boot=8, random_state=0)
    (said,) = [
        str(w.message) for w in caught if "stop short" in str(w.message)
    ]
    assert "2 of the 8 resamples stop short of tau = 11.5" in said
    assert (
        "with 1 refits that failed (1 raised LinAlgError: singular matrix),"
    ) in said
