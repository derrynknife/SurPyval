"""Bayesian fits of the software reliability models
(``JelinskiMoranda.fit_bayes``, ``LittlewoodVerrall.fit_bayes``)."""

import numpy as np
import pytest
from scipy import stats
from scipy.special import gammaln, logsumexp

import surpyval as sp
from surpyval.recurrent import JelinskiMoranda, LittlewoodVerrall
from surpyval.recurrent.software.bayes import (
    BayesianJelinskiMoranda,
    BayesianLittlewoodVerrall,
    JelinskiMorandaTarget,
    LittlewoodVerrallTarget,
)

between = sp.prior.between
X = np.array([3.0, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99])
#: Failures that come faster and faster: no growth, so N has no estimate
WORSE = np.array([30.0, 55, 75, 90, 100, 107, 112, 115])
GAPS = LittlewoodVerrall.from_params([3.0, 10.0, 2.0]).random(40, 1)
ALPHA = {"alpha": between(1, 11)}


# -- Jelinski-Moranda against its closed form ---------------------------------
def _by_number(x, end, prior, a=0.0, b=0.0, top=60_000):
    """The posterior written out: with a Gamma(a, b) prior on phi (flat on
    its log at 0, 0), phi given N is Gamma(n + a, b + sum of (N - i + 1)
    x_i), and the chance of N is a sum over the whole numbers."""
    n = len(x)
    gaps = np.append(np.diff(x, prepend=0.0), end - x[-1])
    N = np.arange(n, top, dtype=float)
    exposure = b + sum((N - i) * gaps[i] for i in range(n + 1))
    lw = (
        gammaln(N + 1)
        - gammaln(N - n + 1)
        - (n + a) * np.log(exposure)
        + prior(N)
    )
    w = np.exp(lw - logsumexp(lw))
    return N, w, stats.gamma(n + a, scale=1.0 / exposure)


def _lognormal(lo, hi):
    mid = 0.5 * (np.log(lo) + np.log(hi))
    sd = 0.5 * (np.log(hi) - np.log(lo)) / stats.norm.ppf(0.95)
    return lambda N: stats.norm.logpdf(np.log(N), mid, sd) - np.log(N)


@pytest.mark.parametrize("x", [X, WORSE], ids=["growth", "no growth"])
@pytest.mark.parametrize("since", [0.0, 25.0])
@pytest.mark.parametrize("a, b", [(0.0, 0.0), (2.0, 150.0)])
def test_jelinski_moranda_against_the_closed_form(x, since, a, b):
    end = x[-1] + since
    priors = {"N": between(12, 60)}
    if a:
        priors["phi"] = sp.Gamma.from_params([a, b])
    given = np.append(x, end) if since else x
    c = np.r_[np.zeros(x.size), 1] if since else None
    model = JelinskiMoranda.fit_bayes(given, c, priors=priors)
    assert type(model) is BayesianJelinskiMoranda and model.method == "grid"
    N, w, rate = _by_number(x, end, _lognormal(12, 60), a, b)
    cdf = np.cumsum(w)
    exact = [N[np.searchsorted(cdf, p)] for p in (0.025, 0.5, 0.975)]
    lo, hi = model.param_cri("N")
    assert [lo, model.params[0], hi] == exact
    for p, at in zip((0.025, 0.975), model.param_cri("phi")):
        assert w @ rate.cdf(at) == pytest.approx(p, abs=3e-4)
    # no failure in the next 10: the mean over phi of exp(-phi (N - n) 10)
    left = N - x.size
    shape, scale = rate.args[0], rate.kwds["scale"]
    ahead = w @ (1 + 10 * left * scale) ** (-shape)
    assert model.next_failure_sf(10.0) == pytest.approx(ahead, rel=1e-5)
    assert model.remaining_faults_cdf([0, 5]) == pytest.approx(
        [w[0], cdf[5]], rel=1e-5
    )
    # (no growth: no estimate, before or after the quiet spell)
    assert (model.mle is None) == (x is WORSE)


def test_a_fixed_number_and_the_evidence():
    held = JelinskiMoranda.fit_bayes(X, priors={"N": sp.prior.fixed(15)})
    exposure = held.target.stats.exposure(15.0)
    exact = stats.gamma(12, scale=1 / exposure).ppf([0.025, 0.975])
    assert np.allclose(held.param_cri("phi"), exact, rtol=1e-4)
    assert np.allclose(held.remaining_faults_cri(), [3, 3])
    # a uniform prior on 12..40 (its ends among them) and Gamma(2, 150)
    model = JelinskiMoranda.fit_bayes(
        X,
        priors={
            "N": sp.prior.uniform(12, 40),
            "phi": sp.Gamma.from_params([2.0, 150.0]),
        },
    )
    N = np.arange(12, 41)
    each = [
        model.target.stats.log_likelihood(float(v), 1.0)
        + model.target.stats.exposure(float(v))
        + 2 * np.log(150.0)
        - gammaln(2.0)
        + gammaln(14.0)
        - 14.0 * np.log(150.0 + model.target.stats.exposure(float(v)))
        for v in N
    ]
    assert model.log_evidence == pytest.approx(
        logsumexp(each) - np.log(N.size), abs=1e-5
    )
    assert model.posterior.points[:, 0].min() == 12
    assert model.posterior.points[:, 0].max() == 40


def test_the_peak_without_priors_is_the_fit():
    # (flat on N at the whole numbers and on log phi)
    target = JelinskiMorandaTarget(X, X[-1], False)
    N = np.arange(12.0, 200.0)
    phi = target.stats.phi_given(N)
    ll = target.log_lik(np.stack([N, phi], axis=1))
    top = int(np.argmax(ll))
    fit = JelinskiMoranda.fit(X)
    assert N[top] == fit.N and phi[top] == pytest.approx(fit.phi)
    assert ll[top] == pytest.approx(fit.log_likelihood, rel=1e-12)
    # Littlewood-Verrall, by the engine's own search over all three
    from surpyval.bayes.engines.grid import find_mode
    from surpyval.bayes.prior import Flat
    from surpyval.bayes.result import bind, log_posterior

    mle = LittlewoodVerrall.fit(GAPS, gaps=True)
    target = LittlewoodVerrallTarget(mle, False)
    bound, _ = bind(target, {n: Flat() for n in target.names})
    post = log_posterior(target, bound)
    rp = target.reparam(bound)
    start = rp.forward(bound.to_phi(mle.params[None, :] * [2.0, 1.5, 1.5]))
    mode, _, _ = find_mode(lambda u: post(rp.inverse(u)), [start[0]])
    at = bound.full_theta(rp.inverse(mode[None, :]))[0]
    assert np.allclose(at, mle.params, rtol=1e-4)


# -- Littlewood-Verrall against a dense grid ----------------------------------
@pytest.mark.parametrize("method", ["auto", "laplace"])
@pytest.mark.parametrize("since", [0.0, 60.0])
def test_littlewood_verrall_against_a_dense_grid(method, since):
    # the likelihood written out, on 90 x 161 x 161 points of (log alpha,
    # psi(1) / alpha, psi(n + 1) / alpha): flat on the last two, the
    # default prior
    given = np.append(GAPS, since) if since else GAPS
    c = np.r_[np.zeros(GAPS.size), 1] if since else None
    model = LittlewoodVerrall.fit_bayes(
        given, c, gaps=True, priors=ALPHA, method=method
    )
    assert type(model) is BayesianLittlewoodVerrall
    assert model.method == ("grid" if method == "auto" else "laplace")
    n = GAPS.size
    log_a = np.linspace(np.log(0.6), np.log(60.0), 90)
    first = np.exp(np.linspace(np.log(0.05), np.log(60.0), 161))
    last = np.exp(np.linspace(np.log(5.0), np.log(150.0), 161))
    share = np.arange(n + 1) / n
    mid = 0.5 * np.log(11.0)
    sd = 0.5 * np.log(11.0) / stats.norm.ppf(0.95)
    w = np.empty((90, 161, 161))
    after = np.empty((90, 161, 161))
    F, G = np.meshgrid(first, last, indexing="ij")
    for k, la in enumerate(log_a):
        a = np.exp(la)
        psi = a * (F[..., None] * (1 - share) + G[..., None] * share)
        ll = np.sum(
            np.log(a)
            + a * np.log(psi[..., :-1])
            - (a + 1) * np.log(psi[..., :-1] + GAPS),
            axis=-1,
        ) + a * np.log(psi[..., -1] / (psi[..., -1] + since))
        w[k] = ll + stats.norm.logpdf(la, mid, sd) + np.log(F) + np.log(G)
        after[k] = (psi[..., -1] / (psi[..., -1] + 10.0)) ** a
    w = np.exp(w - w.max())
    w /= w.sum()
    marginal = np.cumsum(w.sum(axis=(1, 2)))
    # (each limit within 4% of its interval's width on the log scale: the
    # reference's cells are 0.05 wide, and the Laplace draws 2,048)
    exact = np.interp(
        [0.025, 0.975], marginal, log_a + 0.5 * np.diff(log_a)[0]
    )
    got = np.log(model.param_cri("alpha"))
    assert np.all(np.abs(got - exact) < 0.04 * (exact[1] - exact[0]))
    assert model.next_failure_sf(10.0) == pytest.approx(
        np.sum(w * after), abs=2e-3
    )
    order = np.argsort(after.ravel())
    cdf = np.cumsum(w.ravel()[order])
    exact = np.interp([0.025, 0.975], cdf, after.ravel()[order])
    assert np.all(
        np.abs(model.cri(10.0) - exact) < 0.04 * (exact[1] - exact[0])
    )


def test_the_many_point_likelihood_is_the_fits():
    mle = LittlewoodVerrall.fit(
        np.append(GAPS, 9.0),
        np.r_[np.zeros(40), 1],
        gaps=True,
        psi="quadratic",
    )
    target = LittlewoodVerrallTarget(mle, True)
    rng = np.random.default_rng(3)
    theta = mle.params * np.exp(rng.normal(0, 0.4, (50, 3)))
    one = [
        mle._data.log_likelihood(t[0], *mle._data.ends(t[1], t[2]))
        for t in theta
    ]
    assert np.allclose(target.log_lik(theta), one, rtol=1e-12)
    assert np.allclose(target.unit_log_lik(theta).sum(axis=1), one, rtol=1e-12)
    # (psi not positive at every gap: outside the model)
    assert target.log_lik(np.array([[2.0, -5.0, 1.0]]))[0] == -np.inf


# -- the unit of time ---------------------------------------------------------
def test_the_unit_of_time_changes_nothing():
    k = 86400.0
    a, b = (
        JelinskiMoranda.fit_bayes(X * u, priors={"N": between(12, 60)})
        for u in (1.0, k)
    )
    assert np.array_equal(a.param_cri("N"), b.param_cri("N"))
    pa, pb = a.posterior, b.posterior
    assert np.allclose(pa.points, pb.points * [1.0, k], rtol=1e-9)
    assert np.allclose(pa.weights, pb.weights, rtol=1e-9)
    # (the shared lattice quantile of a rate repeats to 1e-6, the level
    # the conformance suite holds the Bayesian fits to, not to 1e-9)
    assert np.allclose(a.param_cri("phi"), b.param_cri("phi") * k, rtol=1e-6)
    assert np.allclose(a.cri(5.0), b.cri(5.0 * k), rtol=1e-9)
    for method in ("grid", "laplace"):
        a, b = (
            LittlewoodVerrall.fit_bayes(
                GAPS * u, gaps=True, priors=ALPHA, method=method
            )
            for u in (1.0, k)
        )
        assert np.allclose(a.params * [1, k, k], b.params, rtol=1e-4)
        assert np.allclose(a.cri(5.0), b.cri(5.0 * k), rtol=1e-4)


# -- the answers agree with each other ----------------------------------------
def _fits():
    return [
        JelinskiMoranda.fit_bayes(X, priors={"N": between(12, 40)}),
        # (2,048 points, where function_cri builds a model at each)
        LittlewoodVerrall.fit_bayes(
            GAPS, gaps=True, priors=ALPHA, method="laplace"
        ),
    ]


@pytest.mark.parametrize("k", [0, 1], ids=["JM", "LV"])
def test_the_answers_and_saving(k):
    model = _fits()[k]
    # each function against the ordinary model's at the same points
    for on in model._on:
        lo, hi = model.cri([2.0, 30.0], on=on).T
        mlo, mhi = model.function_cri(
            lambda m: getattr(m, on)(np.array([2.0, 30.0]))
        ).T
        assert np.allclose([lo, hi], [mlo, mhi], rtol=0.02)
    assert model.current_rate_cri() == pytest.approx(
        model.function_cri(lambda m: m.current_rate()), rel=0.02
    )
    half = model.next_failure_qf(0.5)
    assert model.next_failure_sf(half) == pytest.approx(0.5, abs=1e-9)
    assert model.next_failure_sf(0.0) == pytest.approx(1.0)
    lo, hi = model.quantile_cri(0.5)
    assert lo < half < hi
    assert model.quantile_cri(0.5, bound="lower") > lo
    assert model.cri([[1.0, 2.0]]).shape == (1, 2, 2)
    assert model.waic().elpd == pytest.approx(model.loo().elpd, abs=0.2)
    assert len(model.diagnose(replicates=40).checks) == 4
    again = sp.from_dict(model.to_dict())
    assert type(again) is type(model) and repr(again) == repr(model)
    assert np.array_equal(again.cri([1.0, 5.0]), model.cri([1.0, 5.0]))
    assert np.array_equal(again.params, model.params)
    for name in ("param_cb", "current_rate_cb", "cb"):
        assert not hasattr(model, name)
        with pytest.raises(ValueError, match="credible intervals"):
            getattr(model, name)


def test_no_fault_may_be_left():
    # 12 of at most 13 faults found, and a long quiet spell since
    model = JelinskiMoranda.fit_bayes(
        np.append(X, 300.0),
        np.r_[np.zeros(12), 1],
        priors={"N": sp.prior.uniform(12, 13)},
    )
    none = float(model.remaining_faults_cdf(0))
    assert 0.9 < none < 1
    assert model.next_failure_qf(0.5) == np.inf
    assert model.quantile_cri(0.5)[1] == np.inf
    assert model.next_failure_sf(1e9) == pytest.approx(none)


def test_no_estimate_is_still_a_fit():
    even = np.linspace(5.0, 30.0, 12)
    with pytest.raises(ValueError, match="alpha has no"):
        LittlewoodVerrall.fit(even, gaps=True)
    model = LittlewoodVerrall.fit_bayes(even, gaps=True, priors=ALPHA)
    assert model.mle is None and "max. lik." in repr(model)
    lo, hi = model.param_cri("alpha")
    assert 1 < lo < hi
    assert repr(sp.from_dict(model.to_dict())) == repr(model)


def test_an_earlier_campaigns_data_are_the_prior():
    old = LittlewoodVerrall.fit(GAPS, gaps=True)
    new = LittlewoodVerrall.from_params([3.0, 10.0, 2.0]).random(20, 7)
    model = LittlewoodVerrall.fit_bayes(
        new, gaps=True, priors=[ALPHA, sp.prior.from_fit(old)]
    )
    alone = LittlewoodVerrall.fit_bayes(new, gaps=True, priors=ALPHA)
    width = [np.diff(np.log(m.param_cri("alpha")))[0] for m in (model, alone)]
    assert width[0] < width[1]


# -- what is refused, and its words -------------------------------------------
def test_jelinski_moranda_refusals():
    with pytest.raises(ValueError) as err:
        JelinskiMoranda.fit_bayes(X)
    message = str(err.value)
    assert message.startswith("N, the number of faults, needs a proper prior")
    assert "priors={'N': surpyval.prior.between(12, 60)}" in message
    with pytest.raises(ValueError, match="needs a proper prior"):
        JelinskiMoranda.fit_bayes(X, priors={"N": sp.prior.flat()})
    with pytest.raises(ValueError, match="N is a whole number"):
        JelinskiMoranda.fit_bayes(
            X, priors={"N": between(12, 40)}, method="laplace"
        )
    with pytest.raises(ValueError, match="fixed at 11"):
        JelinskiMoranda.fit_bayes(X, priors={"N": sp.prior.fixed(11)})
    with pytest.raises(ValueError, match="fixed at 15.5"):
        JelinskiMoranda.fit_bayes(X, priors={"N": sp.prior.fixed(15.5)})
    with pytest.raises(ValueError, match="gives no density"):
        JelinskiMoranda.fit_bayes(X, priors={"N": sp.prior.uniform(2, 9)})
    with pytest.raises(ValueError, match="numbers of faults without end"):
        JelinskiMoranda.fit_bayes(X, priors={"N": between(10, 1e14)})
    with pytest.raises(ValueError, match="at least 2 failures"):
        JelinskiMoranda.fit_bayes([3.0], priors={"N": between(1, 9)})


def test_littlewood_verrall_refusals():
    with pytest.raises(ValueError) as err:
        LittlewoodVerrall.fit_bayes(GAPS, gaps=True)
    message = str(err.value)
    assert message.startswith("alpha needs a proper prior")
    assert "priors={'alpha': surpyval.prior.between(1, 11)}" in message
    # flat on the coefficients' own scale asks a second moment of alpha's
    # prior, which a LogLogistic with a shape of 1.5 has not
    heavy = sp.LogLogistic.from_params([3.0, 1.5])
    flat = {"beta0": sp.prior.flat(), "beta1": sp.prior.flat()}
    with pytest.raises(ValueError, match="finite second moment"):
        LittlewoodVerrall.fit_bayes(
            GAPS, gaps=True, priors={"alpha": heavy, **flat}
        )
    LittlewoodVerrall.fit_bayes(GAPS, gaps=True, priors={**ALPHA, **flat})
    with pytest.raises(ValueError, match="at least 5 failures"):
        LittlewoodVerrall.fit_bayes([1.0, 5, 9], priors=ALPHA)
    with pytest.raises(ValueError, match="on must be one of"):
        _fits()[1].cri(5.0, on="cif")


def test_a_poor_approximation_has_no_interval():
    # a prior from almost no scatter in the rates to a great deal: the
    # posterior is a long ridge
    gaps = LittlewoodVerrall.from_params([1.5, 10.0, 2.0]).random(20, 7)
    with pytest.raises(ValueError) as err:
        LittlewoodVerrall.fit_bayes(
            gaps,
            gaps=True,
            priors={"alpha": between(0.1, 1000)},
            method="laplace",
        )
    message = str(err.value)
    assert "No credible interval can be trusted" in message
    assert "Pareto k" in message or "two sets of draws" in message
    assert "method='grid' (the default)" in message


@pytest.mark.parametrize(
    "ask",
    [
        lambda m, a: m.cri(20.0, alpha_ci=a),
        lambda m, a: m.quantile_cri(0.5, alpha_ci=a),
        lambda m, a: m.current_rate_cri(alpha_ci=a),
        lambda m, a: m.remaining_faults_cri(alpha_ci=a),
    ],
    ids=["cri", "quantile_cri", "current_rate_cri", "remaining_faults_cri"],
)
def test_a_level_above_one_half_warns_once(ask):
    # 0.95 for a 95% interval gives a 5% one
    model = JelinskiMoranda.fit_bayes(
        [3, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99],
        priors={"N": sp.prior.between(12, 40)},
    )
    with pytest.warns(UserWarning, match="significance level") as caught:
        ask(model, 0.95)
    assert len(caught) == 1
    with pytest.raises(ValueError, match="alpha_ci"):
        ask(model, 1.5)
