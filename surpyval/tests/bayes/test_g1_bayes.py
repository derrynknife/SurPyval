"""``GeneralizedOneRenewal.fit_bayes``: what is its own among the Bayesian
repair models (``test_renewal_bayes.py`` has what they share).

Checked against:

- an independent brute-force integration, of a likelihood written here from
  the process's definition (the ``j``-th gap is a new Weibull life times ``(1
  + q)**j``), for the evidence, the distribution of ``q``, the life's means and
  each unit's next failure;
- the same in one dimension, where the prior on ``q`` stops at 0 and the
  posterior is piled against it;
- the futures of one set of parameters after another
  (``surpyval.forecasting.followed_futures``), for those followed together;
- the next failure's own probability, which needs no simulation.

Simulation-based calibration is in
``tests/calibration/test_sbc_renewal_bayes.py``.
"""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats
from scipy.special import logsumexp

import surpyval as sp
from surpyval.forecasting import followed_futures
from surpyval.recurrent import GeneralizedOneRenewal
from surpyval.recurrent.renewal._posterior_counts import RescaledFutures

RENEWAL = "perfect repair (a renewal process)"
LIFE = {
    "alpha": sp.LogNormal.from_params([np.log(10.0), 0.5]),
    "beta": sp.LogNormal.from_params([np.log(2.0), 0.4]),
}


def _histories(q, end, items, seed, alpha=10.0, beta=2.0):
    """Units watched to ``end``, from the definition: their gaps, each gap's
    place in its unit, and the data."""
    rng = np.random.default_rng(seed)
    x, i, c, gaps, places = [], [], [], [], []
    for k in range(items):
        now, j = 0.0, 0
        while True:
            gap = alpha * rng.weibull(beta) * (1 + q) ** j
            failed = now + gap <= end
            gaps.append(gap if failed else end - now)
            places.append(j)
            now += gaps[-1]
            x.append(now)
            i.append(k)
            c.append(0 if failed else 1)
            if not failed:
                break
            j += 1
    return tuple(np.array(v) for v in (x, i, c, gaps, places))


@pytest.fixture(scope="module")
def fitted():
    data = _histories(0.1, 40.0, 4, 3)
    x, i, c = data[:3]
    return GeneralizedOneRenewal.fit_bayes(x, i, c=c, priors=LIFE), data


def test_against_a_brute_force_integration(fitted):
    model, (x, i, c, gap, place) = fitted
    assert model.default_priors == {"q": "Uniform(-0.5, 1)"}
    nq, na, nb = 300, 140, 120
    q = -0.5 + 1.5 * (np.arange(nq) + 0.5) / nq
    la = np.log(10.0) + 0.5 * np.linspace(-6, 6, na)
    lb = np.log(2.0) + 0.4 * np.linspace(-6, 6, nb)
    A, B = np.meshgrid(np.exp(la), np.exp(lb), indexing="ij")
    prior = (
        stats.norm.logpdf(la, np.log(10.0), 0.5)[:, None]
        + stats.norm.logpdf(lb, np.log(2.0), 0.4)[None, :]
    )
    lp = np.empty((nq, na, nb))
    for k, at in enumerate(q):
        lp[k] = prior
        for g, j, cut in zip(gap, place, c):
            scale = (1 + at) ** j
            z = g / scale / A
            lp[k] -= z**B
            if not cut:
                lp[k] += np.log(B / A) + (B - 1) * np.log(z) - np.log(scale)
    cell = np.log(la[1] - la[0]) + np.log(lb[1] - lb[0]) - np.log(nq)
    assert model.log_evidence == pytest.approx(logsumexp(lp) + cell, abs=1e-3)
    w = np.exp(lp - logsumexp(lp))
    of_q = w.sum(axis=(1, 2))
    edges = np.array([-0.05, 0.0, 0.05, 0.1, 0.25, 0.5])
    brute = np.array([of_q[q < e].sum() for e in edges])
    np.testing.assert_allclose(
        [model._cdf(e) for e in edges], brute, atol=2e-3
    )
    mass = model.repair_mass(0.05)
    assert list(mass) == [RENEWAL]
    assert mass[RENEWAL] == pytest.approx(brute[2] - brute[0], abs=2e-3)
    points, weights = model.posterior.points, model.posterior.weights
    assert weights @ points[:, 1] == pytest.approx((w * A).sum(), rel=1e-3)
    assert weights @ points[:, 2] == pytest.approx((w * B).sum(), rel=1e-3)
    # each unit's next failure, 4 ahead
    found = model.next_failure_sf(4.0)
    for u in range(4):
        since, j = gap[i == u][-1], place[i == u][-1]
        scale = ((1 + q) ** j)[:, None, None]
        left = (since / scale / A) ** B - ((since + 4.0) / scale / A) ** B
        assert found[u] == pytest.approx((w * np.exp(left)).sum(), abs=1e-3)


@pytest.mark.parametrize("systems", [3, 60])
def test_a_posterior_against_the_end_of_its_prior(systems):
    # The best q is below 0, where the prior stops: the density is highest at
    # the end itself. (The grid's slice there was once a rounding error past
    # it, and held nothing. And with 60 systems q is within 0.02 of the end,
    # where the grid took it to be within 1. Both fits were refused.)
    x, i, c, gap, place = _histories(-0.1, 40.0, systems, 5, beta=1.0)
    with pytest.warns(UserWarning, match="disagree with the prior"):
        model = GeneralizedOneRenewal.fit_bayes(
            x,
            i,
            c=c,
            dist=sp.Exponential,
            priors={"q": sp.prior.uniform(0, 1)},
        )
    # With a flat prior on the log rate, the rate integrates out:
    # Gamma(r) / (sum of the gaps, each over its scale)**r
    n = 200_000
    q = (np.arange(n) + 0.5) / n
    total = sum(g * (1 + q) ** -float(j) for g, j in zip(gap, place))
    lp = -np.sum(place[c == 0]) * np.log1p(q) - np.sum(c == 0) * np.log(total)
    w = np.exp(lp - logsumexp(lp))
    for e in (0.001, 0.003, 0.01, 0.05, 0.1, 0.3):
        assert model._cdf(e) == pytest.approx(w[q < e].sum(), abs=3e-3)
    assert model._cdf(0.0) == 0.0 and model._cdf(1.0) == 1.0
    assert "that q < 0 (each gap shorter than the one before): 0" in (
        model.summary().splitlines()[-1]
    )


def test_a_fixed_ratio_is_where_it_is_held(fitted):
    _, (x, i, c, *_) = fitted
    for value, of_renewal in ((0.0, 1.0), (0.2, 0.0)):
        model = GeneralizedOneRenewal.fit_bayes(
            x, i, c=c, priors={"q": sp.prior.fixed(value), **LIFE}
        )
        assert model.repair_mass(0.05)[RENEWAL] == of_renewal
        assert model._cdf(value) == 1.0 and model._cdf(value, True) == 0.0


@pytest.mark.parametrize("q, side", [(-0.55, "below"), (1.2, "above")])
def test_an_end_the_data_did_not_choose_is_said(q, side):
    x, i = _six(q)
    with pytest.warns(UserWarning, match=f"of its mass {side}") as caught:
        GeneralizedOneRenewal.fit_bayes(x, i, priors=LIFE)
    said = [str(w.message) for w in caught if "of its mass" in str(w.message)]
    assert len(said) == 1 and "uniform(-0.9, 5)" in said[0]
    # A wider prior, given, says nothing
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        GeneralizedOneRenewal.fit_bayes(
            x, i, priors={"q": sp.prior.uniform(-0.9, 5), **LIFE}
        )


def _six(q):
    """Four units, each watched to its sixth failure."""
    rng = np.random.default_rng(8)
    gaps = 10.0 * rng.weibull(2.0, (4, 6)) * (1 + q) ** np.arange(6)
    return np.cumsum(gaps, axis=1).ravel(), np.repeat(np.arange(4), 6)


def test_a_flat_prior_on_the_ratio_is_refused(fitted):
    _, (x, i, c, *_) = fitted
    with pytest.raises(ValueError, match="uniform from -0.5 to 1"):
        GeneralizedOneRenewal.fit_bayes(
            x, i, c=c, priors={"q": sp.prior.flat()}
        )


# -- how many failures --------------------


def test_the_expected_number_is_infinite_where_gaps_can_shrink(fitted):
    model, (x, i, c, *_) = fitted
    with pytest.warns(UserWarning, match="some of the posterior") as caught:
        found = model.mcf([0.0, 5.0, 100.0])
    assert found.tolist() == [0.0, np.inf, np.inf]
    new = model.count([5.0, 100.0], age=[0.0])
    said = str(caught[0].message)
    assert "is below 0" in said and f"{new.finite_mean[1]:.4g}" in said
    assert np.all(new.mean == np.inf) and np.all(np.isfinite(new.finite_mean))
    # Never, where they cannot: finite, and calculated
    model = GeneralizedOneRenewal.fit_bayes(
        x, i, c=c, priors={"q": sp.prior.uniform(0, 1), **LIFE}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = model.mcf([5.0, 100.0])
        after = model.count([5.0, 100.0], age=[0.0], draws=200_000)
    assert np.all(after.infinite == 0)
    assert np.all(np.abs(found - after.mean) < 4 * after.mean_se)


def _one_by_one(model, thetas, failures, now, spans, items, rng):
    """``followed_futures`` at one set of parameters after another."""
    totals = []
    for theta in thetas:
        at = model.target.with_params(theta)
        found, *_ = followed_futures(
            at,
            at._state_of(None, failures, now),
            np.broadcast_to(spans, (len(now), len(spans))),
            items,
            rng,
        )
        totals.append(found)
    return np.array(totals)


def test_futures_followed_together_are_those_of_each_draw():
    # From units part-way through their histories, one of them new; at
    # gaps that shrink, that do not change and that grow.
    x, i, c, *_ = _histories(0.1, 40.0, 4, 3)
    model = GeneralizedOneRenewal.fit_bayes(x, i, c=c, priors=LIFE)
    thetas = np.array([[-0.25, 9.0, 1.6], [0.0, 10.0, 2.5], [0.3, 12.0, 0.8]])
    failures = [np.array([4.0, 11.0]), np.zeros(0), np.array([7.0])]
    now, spans = np.array([13.0, 0.0, 15.0]), np.array([6.0, 25.0])
    items = 20_000
    rng = np.random.default_rng(11)
    apart = _one_by_one(model, thetas, failures, now, spans, items, rng)
    together, _, averages, short = followed_futures(
        RescaledFutures(model.target, thetas, items),
        model.mle._state_of(None, failures, now),
        np.broadcast_to(spans, (3, 2)),
        3 * items,
        rng,
    )
    together = together.reshape(3, items, 2)
    assert not short.any()
    for a, b in zip(apart, together):
        for h in range(2):
            # the share with infinitely many, and with each number
            for k in (np.inf, *range(12)):
                p, r = np.mean(a[:, h] == k), np.mean(b[:, h] == k)
                se = np.sqrt((p * (1 - p) + r * (1 - r)) / items)
                assert abs(p - r) <= 5 * se, (k, p, r)
    assert np.mean(together[0, :, 1] == np.inf) > 0.1
    assert np.all(np.isfinite(together[1:]))
    # none by then: each unit's next failure, whose chance is known
    for theta, found in zip(thetas, together):
        at = model.target.with_params(theta)
        states = at._state_of(None, failures, now)
        none = at.next_failure_sf(spans, states=states).prod(axis=0)
        se = np.sqrt(none * (1 - none) / items)
        assert np.all(np.abs(np.mean(found == 0, axis=0) - none) <= 5 * se)
    assert averages.shape == (3, 2)
    assert np.all(np.isinf(averages[:, 1]))


def test_futures_are_followed_together_only_where_they_can_be(fitted):
    model, _ = fitted
    thetas = model.posterior.points[:5]
    assert RescaledFutures.possible(model.target, thetas)

    def possible(qf, family="GeneralizedOneRenewal"):
        target = SimpleNamespace(
            family_name=family, life=SimpleNamespace(qf=qf)
        )
        return RescaledFutures.possible(target, thetas)

    assert possible(sp.Weibull.qf)
    assert not possible(sp.Weibull.qf, "ARA")
    # A life of one set of parameters at a time: an error, one value, or
    # another set's
    assert not possible(lambda p, a, b: float(a) * p)
    assert not possible(lambda p, a, b: np.max(a) * np.max(p))
    assert not possible(lambda p, a, b: np.max(a) * p)


def test_a_life_taken_one_at_a_time_has_the_same_answers(fitted, monkeypatch):
    model, _ = fitted
    quick = model.count([10.0, 40.0], draws=4000)
    monkeypatch.setattr(RescaledFutures, "possible", lambda *args: False)
    slow = model.count([10.0, 40.0], draws=4000)
    p, r = quick.pmf(np.arange(20)), slow.pmf(np.arange(20))
    se = np.sqrt((p * (1 - p) + r * (1 - r)) / 4000)
    assert np.all(np.abs(p - r) <= 5 * se)
