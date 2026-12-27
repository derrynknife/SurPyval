"""The discrete-time competing-risks regression against references that
share none of its code: the likelihood written out unit by unit and
maximised by scipy, its own reduction to one cause
(``DiscreteTimeRegression``), the Aalen-Johansen estimate
(``CompetingRisks``), and simulated lives with known coefficients (every
seed, size and tolerance fixed before the first run)."""

import json
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy import optimize, stats

import surpyval as sp
from surpyval import (
    CompetingRisks,
    DiscreteTimeCompetingRisks,
    DiscreteTimeRegression,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

LINKS = ("cloglog", "logit")
BASELINES = ("free", "constant", "log")
CRIT = stats.chi2.ppf(0.95, 1)


def _lives(seed=11, size=90, last=6):
    """Lives from two causes with two covariates, some entering late and
    some censored, ``n`` of each: every count to ``last`` has units that
    survive it."""
    rng = np.random.default_rng(seed)
    Z = np.column_stack([rng.integers(0, 2, size), rng.normal(size=size)])
    tl = np.where(rng.uniform(size=size) < 0.2, 1, 0)
    x, e = np.empty(size), np.empty(size, dtype=object)
    for r in range(size):
        a = np.exp(-2.2 + 0.7 * Z[r, 0] + 0.3 * Z[r, 1])
        b = np.exp(-2.5 - 0.4 * Z[r, 0] + 0.5 * Z[r, 1])
        for k in range(tl[r] + 1, last + 1):
            u = rng.uniform() * (1 + a + b)
            x[r] = k
            if u < a + b:
                e[r] = "a" if u < a else "b"
                break
    n = np.where(rng.uniform(size=size) < 0.15, 2, 1)
    return {"x": x, "Z": Z, "e": e, "n": n, "tl": tl}


DATA = _lives()


def _chances(link, eta):
    """The chance of each cause, from its definition."""
    w = np.exp(eta)
    S = w.sum()
    return w / (1 + S) if link == "logit" else w / S * -np.expm1(-S)


def _written_out(link, baseline, d, causes=("a", "b")):
    """The negative log-likelihood of ``d``, over a row for each unit and
    count it was at risk on. Its parameters are laid out cause by cause:
    the baseline, then the coefficients."""
    rows = [
        (k, z, e if k == x else None, n)
        for x, z, e, n, tl in zip(d["x"], d["Z"], d["e"], d["n"], d["tl"])
        for k in range(int(tl) + 1, int(x) + 1)
    ]
    k = np.array([row[0] for row in rows])
    Z = np.array([row[1] for row in rows])
    n = np.array([row[3] for row in rows])
    failed = np.array([[row[2] == j for j in causes] for row in rows])
    lived = ~failed.any(axis=1)
    designs, never = [], []
    for j in causes:
        if baseline == "free":
            counts = sorted({x for x, e in zip(d["x"], d["e"]) if e == j})
            B = (k[:, None] == np.array(counts)) * 1.0
        else:
            B = np.column_stack([np.ones(k.size), np.log(k)])
            B = B[:, : 1 if baseline == "constant" else 2]
        designs.append(np.column_stack([B, Z]))
        never.append(~B.any(axis=1))
    ends = np.cumsum([D.shape[1] for D in designs])[:-1]

    def nll(theta):
        eta = [
            np.where(off, -np.inf, D @ b)
            for D, b, off in zip(designs, np.split(theta, ends), never)
        ]
        w = np.exp(np.array(eta).T)
        S = w.sum(axis=1)
        with np.errstate(all="ignore"):
            if link == "logit":
                log_p, log_q = np.log(w) - np.log1p(S)[:, None], -np.log1p(S)
            else:
                log_p = np.log(w / S[:, None] * -np.expm1(-S)[:, None])
                log_q = -S
        return -(n[lived] @ log_q[lived]) - sum(
            n[failed[:, j]] @ log_p[failed[:, j], j]
            for j in range(len(causes))
        )

    return nll


def _fit(link="cloglog", baseline="free", d=DATA, **kwargs):
    return DiscreteTimeCompetingRisks.fit(
        **d, link=link, baseline=baseline, **kwargs
    )


# -- the likelihood and its maximum ------------------------------------------


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("baseline", BASELINES)
def test_the_fit_maximises_the_likelihood_written_out(link, baseline):
    model = _fit(link, baseline)
    nll = _written_out(link, baseline, DATA)
    assert_allclose(model.neg_ll(), nll(model.params), rtol=1e-12)
    start = np.where(np.isin(model.parameter_names, _coefs(model)), 0.0, -2.0)
    start[[name.endswith("gamma") for name in model.parameter_names]] = 0.0
    found = optimize.minimize(nll, start, method="BFGS", tol=1e-7)
    assert_allclose(found.fun, model.neg_ll(), rtol=1e-9)
    assert_allclose(found.x, model.params, atol=2e-4)


def _coefs(model):
    return [f"{e}: {c}" for e in model.causes for c in model.columns]


def _hessian(f, x, h=1e-4):
    p = x.size
    out = np.empty((p, p))
    for i in range(p):
        for j in range(p):
            ei, ej = np.eye(p)[i] * h, np.eye(p)[j] * h
            out[i, j] = (
                f(x + ei + ej)
                - f(x + ei - ej)
                - f(x - ei + ej)
                + f(x - ei - ej)
            ) / (4 * h * h)
    return out


def test_covariance_is_the_inverse_curvature_under_the_logit():
    # (the canonical link: the observed and the expected information are
    # one; the terms between causes are not 0)
    model = _fit("logit", "constant")
    nll = _written_out("logit", "constant", DATA)
    want = np.linalg.inv(_hessian(nll, model.params))
    assert_allclose(model.covariance(), want, atol=2e-5)
    assert abs(want[0, 3]) > 1e-3


def test_covariance_is_the_expected_information_under_the_cloglog():
    # (summed over every outcome of every row from the definition of the
    # chances, by differences)
    model = _fit("cloglog", "constant")
    info = np.zeros((6, 6))

    def chances(theta, z):
        eta = [theta[0] + z @ theta[1:3], theta[3] + z @ theta[4:]]
        P = _chances("cloglog", np.array(eta))
        return np.r_[1 - P.sum(), P]

    for x, z, n, tl in zip(DATA["x"], DATA["Z"], DATA["n"], DATA["tl"]):
        P = chances(model.params, z)
        J = np.array(
            [
                (chances(model.params + h, z) - chances(model.params - h, z))
                / 2e-5
                for h in 1e-5 * np.eye(6)
            ]
        )
        info += n * (x - tl) * (J / P) @ J.T
    assert_allclose(model.covariance(), np.linalg.inv(info), rtol=1e-6)


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("baseline", BASELINES)
def test_one_cause_is_the_discrete_time_regression(link, baseline):
    c = np.array([v is None for v in DATA["e"]], dtype=int)
    e = np.where(c == 1, None, "a")
    args = {k: DATA[k] for k in ("x", "Z", "n", "tl")}
    own = {"link": link, "baseline": baseline}
    many = DiscreteTimeCompetingRisks.fit(e=e, **args, **own)
    one = DiscreteTimeRegression.fit(c=c, **args, **own)
    assert_allclose(many.params, one.params, rtol=1e-9)
    assert_allclose(many.covariance(), one.covariance(), rtol=1e-8)
    assert_allclose(many.log_likelihood, one.log_likelihood, rtol=1e-13)
    for name in ("aic", "aic_c", "bic"):
        assert_allclose(getattr(many, name)(), getattr(one, name)())
    k, z = [1, 3, 5, 6], DATA["Z"][:4]
    assert_allclose(many.sf(k, z), one.sf(k, z), rtol=1e-10)
    assert_allclose(many.cif(k, z, "a"), one.ff(k, z), rtol=1e-10)
    assert_allclose(many.hf(k, z, "a"), one.hf(k, z), rtol=1e-10)
    assert_allclose(many.df(k, z), one.df(k, z), rtol=1e-10)
    for method in ("wald", "lr"):
        ask = {"method": method}
        for on in ("sf", "ff", "Hf", "hf"):
            assert_allclose(
                many.cb(k, z, on=on, **ask), one.cb(k, z, on=on, **ask), 1e-7
            )
        assert_allclose(
            many.cb(k, z, "a", on="hf", **ask),
            one.cb(k, z, on="hf", **ask),
            rtol=1e-7,
        )
        assert_allclose(
            many.param_cb("a: coef_1", **ask),
            one.param_cb("coef_1", **ask),
            rtol=1e-7,
        )
    # (the likelihood ratio does not depend on the scale searched)
    assert_allclose(
        many.cb(k, z, "a", method="lr"),
        one.cb(k, z, on="ff", method="lr"),
        rtol=1e-6,
    )


@pytest.mark.parametrize("link", LINKS)
def test_without_covariates_it_is_the_aalen_johansen_estimate(link):
    # (the last count's units all fail, from both causes, and cause "c"
    # has failures on some counts only)
    x = [1, 1, 2, 2, 3, 3, 3, 4, 5, 5, 6, 6, 6, 7, 7, 7]
    e = list("ab") + [None] + list("cab") + [None] + list("ac")
    e += [None, "b", "b", "a", "a", "b", "a"]
    tl = [0, 0, 0, 1, 0, 0, 2, 0, 0, 1, 0, 0, 3, 0, 0, 0]
    n = [1, 2, 1, 1, 3, 1, 1, 1, 2, 1, 1, 1, 1, 1, 2, 1]
    model = DiscreteTimeCompetingRisks.fit(x, None, e, n=n, tl=tl, link=link)
    aj = CompetingRisks.fit(x, e, n=n, tl=tl)
    k = np.arange(1.0, 8.0)
    for cause in "abc":
        assert_allclose(
            model.cif(k, event=cause), aj.cif(k, cause), atol=1e-13
        )
    # (the product limit; CompetingRisks.sf is exp(-Nelson-Aalen))
    survive = 1 - sum(aj.cif(k, cause) for cause in "abc")
    assert_allclose(model.sf(k), survive, atol=1e-13)
    assert model.sf(7) == 0.0
    assert model.parameter_names.count("b - a: alpha_7") == 1
    assert_allclose(sum(model.probability_of_cause(None, v) for v in "abc"), 1)


@pytest.mark.parametrize("link", LINKS)
def test_a_count_every_unit_fails_on_keeps_the_split_of_its_causes(link):
    # The likelihood rises for ever as both baselines grow there, to that of
    # the causes' split alone: a common baseline of 45 is that limit to
    # rounding, so the likelihood written out has its maximum here.
    d = _lives(5, 60, 4)
    on = d["x"] == 4
    d["e"][on] = np.where(np.arange(on.sum()) % 3 == 0, "a", "b")
    model = _fit(link, "free", d)
    assert "b - a: alpha_4" in model.parameter_names
    nll = _written_out(link, "free", d)
    at = [model.parameter_names.index("b - a: alpha_4")]
    common = 45.0 if link == "logit" else 5.5
    where = 3  # (the place of cause a's own baseline on count 4)

    def full(theta):
        out = np.insert(theta, where, common)
        out[at[0] + 1] += out[where]
        return out

    # (survival is e^-45, or exp(-e^5.5), and no unit had it)
    assert_allclose(nll(full(model.params)), model.neg_ll(), rtol=1e-12)
    found = optimize.minimize(
        lambda t: nll(full(t)), model.params + 0.1, method="BFGS", tol=1e-7
    )
    assert_allclose(found.fun, model.neg_ll(), rtol=1e-9)
    assert_allclose(found.x, model.params, atol=3e-4)
    z = d["Z"][:3]
    assert_allclose(model.hf(4, z), 1.0)
    want = [_chances(link, _eta(model, zi, 4, common)) for zi in z]
    assert_allclose(model.hf(4, z, "a"), [w[0] for w in want], rtol=1e-9)
    assert np.all(np.isinf(model.alpha[:, -1]))


def _eta(model, z, k, common):
    names = model.parameter_names
    b = model.params[names.index(f"b - a: alpha_{k}")]
    return np.array([common, common + b]) + model.beta @ z


def test_a_binomial_regression_per_cause_is_another_model():
    # The other causes' failures taken as survivals: not the maximum, and
    # its causes' chances can add up to more than 1.
    model = _fit("logit", "constant")
    split = []
    for cause in model.causes:
        c = np.array([v != cause for v in DATA["e"]], dtype=int)
        rest = {k: DATA[k] for k in ("x", "Z", "n", "tl")}
        one = DiscreteTimeRegression.fit(
            c=c, link="logit", baseline="constant", **rest
        )
        split.append(one.params)
    nll = _written_out("logit", "constant", DATA)
    assert nll(np.concatenate(split)) > model.neg_ll() + 0.1


# -- predictions --------------------------------------------------------------


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("baseline", BASELINES)
def test_incidences_are_the_sums_over_the_counts(link, baseline):
    model = _fit(link, baseline)
    z = np.array([1.0, -0.4])
    S, F, seen = 1.0, np.zeros(2), []
    for k in range(1, 7):
        h = np.array([model.hf(k, z, v) for v in model.causes])
        if baseline != "free":
            q = 1 if baseline == "constant" else 2
            b = model.params.reshape(2, -1)
            base = b[:, 0] + (b[:, 1] * np.log(k) if q == 2 else 0.0)
            assert_allclose(h, _chances(link, base + b[:, q:] @ z), rtol=1e-12)
        assert_allclose(model.hf(k, z), h.sum())
        assert_allclose(
            [model.iif(k, z, v) for v in model.causes], S * h, rtol=1e-12
        )
        assert_allclose(model.df(k, z), S * h.sum(), rtol=1e-12)
        F, S = F + S * h, S * (1 - h.sum())
        seen.append(F.copy())
        assert_allclose(model.sf(k, z), S, rtol=1e-12)
    for j, cause in enumerate(model.causes):
        got = model.cif(np.arange(1, 7), z, cause)
        assert_allclose(got, np.array(seen)[:, j], rtol=1e-12)
        assert_allclose(model.cif(3.7, z, cause), got[2])
        assert model.cif(0, z, cause) == 0.0
        assert np.isnan(model.cif(np.nan, z, cause))
    both = sum(model.cif([2, 5], z, v) for v in model.causes)
    assert_allclose(model.cif([2, 5], z), both, rtol=1e-12)


def test_the_eventual_probability_of_a_cause():
    z = DATA["Z"][:3]
    for baseline in ("constant", "log"):
        model = _fit(baseline=baseline)
        got = [model.probability_of_cause(z, v) for v in model.causes]
        assert_allclose(np.sum(got, axis=0), 1.0, rtol=1e-12)
        assert_allclose(got[0], model.cif(5000, z, "a"), rtol=1e-10)
    free = _fit()
    with pytest.raises(ValueError, match=r"Use cif\(6, Z, event\)"):
        free.probability_of_cause(z, "a")
    assert_allclose(free.cif(np.inf, z, "a"), free.cif(6, z, "a"))


# -- bounds -------------------------------------------------------------------


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("baseline", BASELINES)
def test_the_derivatives_of_an_incidence(link, baseline):
    model = _fit(link, baseline)
    fit, zs = model._curve, model._design.scaled(np.array([1.0, 0.5]))
    path = fit.path(4.0, zs)
    eye = np.eye(model._design.size)
    for cause in (0, 1, None):
        value, grad, hess = fit.functional(path, cause)
        near = [
            [fit.functional(path, cause, fit.bs + s * 1e-5 * v) for v in eye]
            for s in (1, -1)
        ]
        up, down = near
        want = [(u[0] - d[0]) / 2e-5 for u, d in zip(up, down)]
        assert_allclose(grad, want, atol=1e-9)
        want = [(u[1] - d[1]) / 2e-5 for u, d in zip(up, down)]
        assert_allclose(hess, want, atol=1e-9)
        kind = {"on": "Hf"} if cause is None else {}
        target = (
            model.Hf(4, [1.0, 0.5])
            if kind
            else model.cif(4, [1.0, 0.5], model.causes[cause])
        )
        assert_allclose(value, target, rtol=1e-12)


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("baseline", BASELINES)
def test_the_derivatives_of_an_incidence_s_last_step(link, baseline):
    model = _fit(link, baseline)
    fit, zs = model._curve, model._design.scaled(np.array([1.0, 0.5]))
    path = fit.path(4.0, zs)
    if baseline == "constant":
        path = type(path)(np.ones(2), np.array([zs, zs]), np.array([3.0, 1.0]))

    def last(b):
        return fit.functional(path, 1, b, last=True)

    value, grad, hess = last(fit.bs)
    assert_allclose(value, model.iif(4, [1.0, 0.5], "b"), rtol=1e-12)
    eye = 1e-5 * np.eye(model._design.size)
    near = [(last(fit.bs + v), last(fit.bs - v)) for v in eye]
    want = [(up[0] - down[0]) / 2e-5 for up, down in near]
    assert_allclose(grad, want, atol=1e-9)
    want = [(up[1] - down[1]) / 2e-5 for up, down in near]
    assert_allclose(hess, want, atol=1e-9)


@pytest.mark.parametrize("link", LINKS)
def test_bounds_of_a_saturated_model_s_rate_are_a_proportion_s(link):
    """With a free baseline, no covariates and nothing censored before the
    last count, the chance of failing on a count from a cause is a share of
    the units, and its bounds are those of a binomial proportion."""
    x = np.repeat([1, 1, 2, 2, 3, 3, 3], [6, 9, 5, 4, 9, 7, 20])
    e = np.repeat(
        np.array(["a", "b", "a", "b", "a", "b", None]), [6, 9, 5, 4, 9, 7, 20]
    )
    model = DiscreteTimeCompetingRisks.fit(x, None, e, link=link)
    N = x.size
    for k, failed in ((1, 6), (2, 5), (3, 9)):
        q = failed / N
        half = stats.norm.ppf(0.975) / np.sqrt(N * q * (1 - q))
        want = 1 / (1 + (1 - q) / q * np.exp([half, -half]))
        assert_allclose(model.iif_cb(k, None, "a"), want, rtol=1e-10)

        def over(p, failed=failed, q=q):
            gone = failed * np.log(q / p)
            return 2 * (gone + (N - failed) * np.log((1 - q) / (1 - p))) - CRIT

        want = [
            optimize.brentq(over, low, high, xtol=1e-15)
            for low, high in ((1e-9, q), (q, 1 - 1e-9))
        ]
        got = model.iif_cb(k, None, "a", method="lr")
        assert_allclose(got, want, rtol=1e-8)
        # (one side of it, and the bootstrap's refits)
        upper = model.iif_cb(k, None, "a", alpha_ci=0.025, bound="upper")
        assert_allclose(upper, model.iif_cb(k, None, "a")[1], rtol=1e-12)
        ask = {"n_boot": 40, "random_state": 3}
        for method in ("bootstrap", "bca"):
            low, high = model.iif_cb(k, None, "a", method=method, **ask)
            assert low < q < high


def test_a_rate_is_0_off_the_whole_counts():
    model = _fit("cloglog", "constant")
    z = DATA["Z"][0]
    for method in ("wald", "lr"):
        got = model.iif_cb([0, 2.5, np.inf, np.nan], z, "a", method=method)
        assert_allclose(got, [[0, 0], [0, 0], [0, 0], [np.nan, np.nan]])
    with pytest.raises(ValueError, match="event"):
        model.iif_cb(2, z)


def _extremes(nll, value, theta, top):
    """The least and the greatest ``value`` where ``nll <= top``, by SLSQP
    from the maximum and from other points, with no use of the model."""
    rng = np.random.default_rng(3)
    ends = []
    for sign in (1.0, -1.0):
        best = np.inf
        for r in range(6):
            start = theta + (0 if r == 0 else 0.3) * rng.normal(
                size=theta.size
            )
            found = optimize.minimize(
                lambda t: sign * value(t),
                start,
                constraints={"type": "ineq", "fun": lambda t: top - nll(t)},
                method="SLSQP",
                options={"ftol": 1e-13, "maxiter": 500},
            )
            if nll(found.x) <= top + 1e-6:
                best = min(best, found.fun)
        ends.append(sign * best)
    return ends


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("baseline", ["constant", "log"])
def test_likelihood_ratio_bounds_are_the_regions_extremes(link, baseline):
    d = _lives(7, 40, 5)
    model = _fit(link, baseline, d)
    nll = _written_out(link, baseline, d)
    z, q = np.array([1.0, 0.3]), 1 if baseline == "constant" else 2

    def curves(theta):
        b = theta.reshape(2, -1)
        S, F = 1.0, np.zeros(2)
        for k in range(1, 5):
            base = b[:, 0] + (b[:, 1] * np.log(k) if q == 2 else 0.0)
            h = _chances(link, base + b[:, q:] @ z)
            F, S = F + S * h, S * (1 - h.sum())
        return F, h, S

    top = model.neg_ll() + CRIT / 2
    ask = {"method": "lr"}

    def logit(v):
        with np.errstate(all="ignore"):
            return np.log(v / (1 - v))

    for j, cause in enumerate(model.causes):
        want = _extremes(
            nll, lambda t: logit(curves(t)[0][j]), model.params, top
        )
        got = logit(model.cb(4, z, cause, **ask))
        assert_allclose(got, want, atol=2e-5)
    want = _extremes(nll, lambda t: logit(curves(t)[1][1]), model.params, top)
    got = logit(model.cb(4, z, "b", on="hf", **ask))
    assert_allclose(got, want, atol=2e-5)

    def on_4(theta):  # (the chance of failing on it from b)
        _, h, S = curves(theta)
        return logit(S / (1 - h.sum()) * h[1])

    want = _extremes(nll, on_4, model.params, top)
    got = logit(model.iif_cb(4, z, "b", **ask))
    assert_allclose(got, want, atol=2e-5)
    want = _extremes(nll, lambda t: logit(curves(t)[2]), model.params, top)
    assert_allclose(logit(model.cb(4, z, on="sf", **ask)), want, atol=2e-5)


def test_likelihood_ratio_bounds_of_a_coefficient():
    # (the likelihood written out, maximised with the coefficient held)
    model = _fit("cloglog", "constant")
    nll = _written_out("cloglog", "constant", DATA)
    r = model.parameter_names.index("b: coef_0")
    for end in model.param_cb("b: coef_0", method="lr"):
        found = optimize.minimize(
            lambda t: nll(np.insert(t, r, end)),
            np.delete(model.params, r),
            method="BFGS",
            tol=1e-7,
        )
        assert_allclose(2 * (found.fun - model.neg_ll()), CRIT, rtol=1e-6)


def test_wald_bounds_are_the_delta_method():
    model = _fit("logit", "constant")
    z = np.array([1.0, 0.3])

    def logit_F(theta):
        b = theta.reshape(2, -1)
        h = _chances("logit", b[:, 0] + b[:, 1:] @ z)
        F = h[0] / h.sum() * (1 - (1 - h.sum()) ** 4)
        return np.log(F / (1 - F))

    eye = 1e-5 * np.eye(6)
    g = [
        (logit_F(model.params + v) - logit_F(model.params - v)) / 2e-5
        for v in eye
    ]
    se = np.sqrt(np.array(g) @ model.covariance() @ g)
    t = logit_F(model.params) + stats.norm.ppf([0.025, 0.975]) * se
    assert_allclose(model.cb(4, z, "a"), 1 / (1 + np.exp(-t)), rtol=1e-7)


def test_bounds_agree_across_targets_and_sides():
    model = _fit()
    k, z = [2, 5], DATA["Z"][:2]
    for method in ("wald", "lr", "bootstrap", "bca"):
        ask = {"method": method, "n_boot": 60, "random_state": 2}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sf = model.cb(k, z, on="sf", **ask)
            assert_allclose(model.cb(k, z, on="F", **ask), 1 - sf[:, ::-1])
            H = model.cb(k, z, on="Hf", **ask)
            both = model.cb(k, z, "b", **ask, alpha_ci=0.2)
            low = model.cb(k, z, "b", **ask, alpha_ci=0.1, bound="lower")
        assert_allclose(H, -np.log(sf[:, ::-1]), rtol=1e-7)
        est = model.cif(k, z, "b")
        assert np.all((both[:, 0] < est) & (est < both[:, 1]))
        assert_allclose(low, both[:, 0], rtol=1e-8)


@pytest.mark.parametrize("name", ["cb", "cb_tvc"])
def test_a_level_given_as_the_confidence_is_warned_of(name):
    model, where = _fit(), {"xl": [0]} if name == "cb_tvc" else {}
    z = [[1.0, 0.2]] if where else [1.0, 0.2]
    with pytest.warns(UserWarning, match="alpha_ci"):
        getattr(model, name)(2, z, "a", alpha_ci=0.95, **where)
    with pytest.warns(UserWarning, match="tested up to 99%"):
        getattr(model, name)(2, z, "a", alpha_ci=0.005, method="lr", **where)


def test_bootstrap_bounds_are_the_refits_percentiles():
    # The units drawn as the package draws them (one multinomial of the
    # units over the rows), and each resample fitted by the public fit.
    model = _fit("logit", "constant")
    z, n = DATA["Z"][3], DATA["n"]
    rng = np.random.default_rng(4)
    got, slopes = [], []
    for _ in range(50):
        draw = rng.multinomial(n.sum(), n / n.sum())
        again = _fit("logit", "constant", {**DATA, "n": draw})
        got.append(again.cif(4, z, "b"))
        slopes.append(again.beta[1, 0])
    ask = {"method": "bootstrap", "n_boot": 50, "random_state": 4}
    logit = np.log(np.array(got) / (1 - np.array(got)))
    want = 1 / (1 + np.exp(-np.quantile(logit, [0.05, 0.95])))
    assert_allclose(model.cb(4, z, "b", alpha_ci=0.1, **ask), want, rtol=1e-9)
    assert_allclose(
        model.param_cb("b: coef_0", alpha_ci=0.1, **ask),
        np.quantile(slopes, [0.05, 0.95]),
        rtol=1e-8,
    )


def test_a_resample_without_a_cause_is_kept_at_its_limit():
    x = [1, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    e = ["a", "b", "a", None, "a", None, "a", None, "a", None]
    model = DiscreteTimeCompetingRisks.fit(x, None, e, baseline="constant")
    with pytest.warns(UserWarning, match="no finite maximum") as caught:
        lo, hi = model.cb(
            4, None, "b", method="bootstrap", n_boot=80, random_state=1
        )
    assert len(caught) == 1
    assert lo == 0.0 < hi < 1.0


# -- what the data do not determine -------------------------------------------


@pytest.mark.parametrize("link", LINKS)
@pytest.mark.parametrize("baseline", BASELINES)
def test_a_separated_cause_is_refused_by_name(link, baseline):
    d = {**DATA, "e": DATA["e"].copy()}
    gone = (d["Z"][:, 0] == 1) & (d["e"] == "b")
    d["e"][gone] = None
    with pytest.raises(
        NoFiniteMaximumError,
        match="coefficient.s. 'coef_0' of cause 'b' run to infinity",
    ):
        _fit(link, baseline, d)
    # (it is of the cause alone: without it the others are fitted)
    d["e"][d["e"] == "b"] = None
    assert np.all(np.isfinite(_fit(link, baseline, d).beta))


def test_a_log_baseline_can_separate_a_cause():
    x = [1, 1, 2, 3, 3, 4, 5, 5]
    e = ["b", "b", "a", "a", None, "a", None, "a"]
    with pytest.raises(
        NoFiniteMaximumError, match="'gamma' .* of cause 'b' run to infinity"
    ):
        DiscreteTimeCompetingRisks.fit(x, None, e, baseline="log")
    with pytest.raises(ValueError, match="more than one count"):
        DiscreteTimeCompetingRisks.fit(
            [1, 1, 1], None, ["a", "b", None], baseline="log"
        )


def test_a_column_is_aliased_for_the_cause_that_does_not_tell_of_it():
    # Cause b fails on count 1 only, where every unit at risk has z1 = 0
    # (the units with z1 = 1 enter later).
    x = np.r_[1, 1, 1, 2, 2, 3, 3, 2, 3, 3, 4, 4]
    e = np.array([*"bba", "a", None, "a", None, "a", None, "a", None, "a"])
    e = np.array([None if v == "None" else v for v in e], dtype=object)
    z0 = np.r_[1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 0, 0]
    z1 = np.r_[np.zeros(7), np.ones(5)]
    tl = np.r_[np.zeros(7), np.ones(5)]
    Z = np.column_stack([z0, z1])
    with pytest.warns(UserWarning, match=r"1 \(for 'b'\) of Z cannot") as got:
        model = DiscreteTimeCompetingRisks.fit(x, Z, e, tl=tl)
    assert len(got) == 1
    assert_allclose(np.isnan(model.beta), [[False, False], [False, True]])
    assert model.aliased.tolist() == [1]
    # The coefficient is 0 in predictions, and has no bound.
    assert_allclose(model.hf(1, [1, 1], "b"), model.hf(1, [1, 0], "b"), 0.5)
    with pytest.warns(UserWarning):
        assert np.all(np.isnan(model.param_cb("b: coef_1", method="lr")))


def test_a_constant_or_repeated_column_is_aliased_for_every_cause():
    Z = np.column_stack([DATA["Z"], np.full(90, 3.0), DATA["Z"][:, 1] * 2])
    with pytest.warns(UserWarning, match=r"column\(s\) 2, 3 of Z"):
        model = _fit(d={**DATA, "Z": Z})
    assert np.all(np.isnan(model.beta[:, 2:]))
    plain = _fit()
    assert_allclose(model.beta[:, :2], plain.beta, rtol=1e-8)
    assert_allclose(model.log_likelihood, plain.log_likelihood, rtol=1e-12)


def test_refusals_say_what_to_do():
    fit = DiscreteTimeCompetingRisks.fit
    x, e = [1, 2, 3, 4], ["a", "b", "a", None]
    for args, text in (
        ({"link": "probit"}, "no joint model of several causes"),
        ({"link": "log"}, "link must be one of"),
        ({"baseline": "spline"}, "baseline must be one of"),
        ({"c": [0, 0, 2, 1]}, "ParametricCompetingRisksRegression"),
        ({"c": [0, 0, 0, 0]}, "masked cause"),
        ({"tr": [9, 9, 9, 9]}, "Right truncation"),
        ({"w": [1, 1, 1, 1]}, "w"),
        ({"tl": [1, 0, 0, 0]}, "x > tl"),
        ({"n": [0, 0, 0, 0]}, "count weight n of 0"),
    ):
        with pytest.raises(ValueError, match=text):
            fit(x, None, e, **args)
    with pytest.raises(ValueError, match="DiscreteTimeRegression"):
        fit(x, None, None)
    with pytest.raises(ValueError, match="no unit failed"):
        fit(x, None, [None] * 4)
    with pytest.raises(ValueError, match="whole"):
        fit([1.5, 2, 3, 4], None, e)
    model = fit(x, None, e)
    with pytest.raises(ValueError, match="Unknown cause 'z'"):
        model.cif(2, event="z")
    for name in ("sf", "ff", "Hf", "df"):
        with pytest.raises(ValueError, match="Use cif"):
            getattr(model, name)(2, event="a")
    with pytest.raises(ValueError, match="takes no event"):
        model.cb(2, event="a", on="sf")
    with pytest.raises(ValueError, match="on='iif' is not bounded"):
        model.cb(2, event="a", on="iif")
    with pytest.raises(ValueError, match="event"):
        model.cb(2)


# -- covariates that change ---------------------------------------------------


def _split_rows(d):
    """Each life of ``d`` cut into a row per count."""
    rows = []
    for r in range(d["x"].size):
        for k in range(int(d["tl"][r]) + 1, int(d["x"][r]) + 1):
            e = d["e"][r] if k == d["x"][r] else None
            rows.append((r, k - 1, k, e, d["Z"][r], d["n"][r]))
    i, xl, xr, e, Z, n = zip(*rows[::-1])
    return {"i": i, "xl": xl, "xr": xr, "e": list(e), "Z": Z, "n": n}


def test_rows_of_one_unit_are_the_unit():
    whole, cut = _fit(), DiscreteTimeCompetingRisks.fit_tvc(
        **_split_rows(DATA)
    )
    assert cut.is_tvc and not whole.is_tvc
    assert_allclose(cut.params, whole.params, rtol=1e-10)
    assert_allclose(cut.covariance(), whole.covariance(), rtol=1e-9)
    ask = {"method": "bootstrap", "n_boot": 40, "random_state": 5}
    z = DATA["Z"][0]
    assert_allclose(
        cut.cb(4, z, "a", **ask), whole.cb(4, z, "a", **ask), rtol=1e-8
    )


def test_a_covariate_that_changes_gives_each_count_its_own():
    d = _split_rows(DATA)
    xr = np.array(d["xr"])
    Z = np.column_stack([np.array(d["Z"])[:, 0], (xr > 2) * 1.0])
    model = DiscreteTimeCompetingRisks.fit_tvc(
        **{**d, "Z": Z}, baseline="constant", link="logit"
    )
    nll = 0.0
    for r in range(xr.size):
        b = model.params.reshape(2, -1)
        P = _chances("logit", b[:, 0] + b[:, 1:] @ Z[r])
        e = d["e"][r]
        chance = 1 - P.sum() if e is None else P["ab".index(e)]
        nll -= d["n"][r] * np.log(chance)
    assert_allclose(model.neg_ll(), nll, rtol=1e-12)
    # Along a path the covariate changes after count 2.
    path = sp.StepSchedule.from_changepoints([0, 2], [[1, 0], [1, 1]])
    S, F = 1.0, 0.0
    for k in range(1, 6):
        z = [1, 1.0 * (k > 2)]
        F += S * model.hf(k, z, "b")
        S *= 1 - model.hf(k, z)
        assert_allclose(model.cif_tvc(k, path, "b"), F, rtol=1e-12)
        assert_allclose(model.sf_tvc(k, path), S, rtol=1e-12)
    later = model.cif_tvc([2, 5], path, "b", given=3)
    want = (F - model.cif_tvc(3, path, "b")) / model.sf_tvc(3, path)
    assert_allclose(later, [0.0, want], atol=1e-14)


@pytest.mark.parametrize("baseline", BASELINES)
def test_a_path_that_never_changes(baseline):
    model = _fit(baseline=baseline)
    z = DATA["Z"][4]
    path = sp.StepSchedule.from_changepoints([0], [z])
    k = [1, 4, 6]
    assert_allclose(model.cif_tvc(k, path, "a"), model.cif(k, z, "a"))
    for method in ("wald", "lr"):
        assert_allclose(
            model.cb_tvc(k, path, "a", method=method),
            model.cb(k, z, "a", method=method),
            rtol=1e-7,
        )
    with pytest.raises(ValueError, match="that count's covariates alone"):
        model.cb_tvc(k, path, "a", on="hf")


# -- draws, saving, frames ----------------------------------------------------


@pytest.mark.parametrize("baseline", BASELINES)
def test_draws_have_the_models_incidences(baseline):
    model = _fit(baseline=baseline)
    z = DATA["Z"][:2]
    size = 20000
    draws, rows = model.random(size, z, random_state=8)
    for r in range(2):
        own = draws[r * size : (r + 1) * size]
        assert_allclose(rows[r * size], z[r])
        for cause in "ab":
            for k in (1, 3, 6):
                p = model.cif(k, z[r], cause)
                share = np.mean((own["x"] <= k) & (own["e"] == cause))
                assert abs(share - p) < 4.5 * np.sqrt(p * (1 - p) / size)
    alive = np.isinf(draws["x"])
    assert alive.any() == (baseline == "free")
    assert all(v is None for v in draws["e"][alive])


def test_saved_and_read_back():
    e = np.empty(90, dtype=object)
    for r, v in enumerate(DATA["e"]):
        e[r] = None if v is None else (v, 1)
    for model in (
        _fit(d={**DATA, "e": e}),
        DiscreteTimeCompetingRisks.fit_tvc(**_split_rows(DATA)),
    ):
        back = sp.from_dict(json.loads(json.dumps(model.to_dict())))
        assert back.causes == model.causes
        cause, z = model.causes[1], DATA["Z"][:2]
        assert back.parameter_names == model.parameter_names
        assert_allclose(
            back.cif([2, 5], z, cause), model.cif([2, 5], z, cause)
        )
        ask = {"method": "bootstrap", "n_boot": 40, "random_state": 5}
        assert_allclose(
            back.cb(4, z, cause, **ask), model.cb(4, z, cause, **ask)
        )
        assert_allclose(
            back.cb(4, z, cause, method="lr"),
            model.cb(4, z, cause, method="lr"),
            rtol=1e-8,
        )


def test_from_a_frame():
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({k: DATA[k] for k in ("x", "e", "n", "tl")})
    df["z0"], df["z1"] = DATA["Z"].T
    df["kind"] = np.where(df["z0"] == 1, "new", "old")
    names = {"x_col": "x", "e_col": "e", "n_col": "n", "tl_col": "tl"}
    fit = DiscreteTimeCompetingRisks.fit_from_df
    model = fit(df, Z_cols=["z0", "z1"], **names)
    assert_allclose(model.params, _fit().params, rtol=1e-12)
    assert model.parameter_names[-1] == "b: z1"
    by = fit(df, formula="C(kind, contr.treatment('old')) + z1", **names)
    new = pd.DataFrame({"kind": ["new"], "z1": [0.2]})
    assert_allclose(by.cif(3, new, "a"), model.cif(3, [[1, 0.2]], "a"))
    with pytest.raises(ValueError, match="nope"):
        fit(df, "x", "nope")


# -- simulated lives ----------------------------------------------------------


def test_grouped_proportional_hazards_recovers_the_continuous_life():
    # Continuous lives with constant cause-specific hazards 0.10 and 0.05
    # a unit of time, multiplied by exp(beta z), seen in whole counts and
    # followed for 8: cloglog, whose alphas are the logs of the hazards.
    # 6,000 lives, seed 2412; within 4 standard errors.
    rng = np.random.default_rng(2412)
    size = 6000
    z = rng.integers(0, 2, size)
    rates = np.column_stack([0.10 * np.exp(0.6 * z), 0.05 * np.exp(-0.5 * z)])
    t = rng.exponential(1 / rates.sum(axis=1))
    first = rng.uniform(size=size) < rates[:, 0] / rates.sum(axis=1)
    x = np.minimum(np.ceil(t), 8)
    e = np.where(t > 8, None, np.where(first, "a", "b"))
    model = DiscreteTimeCompetingRisks.fit(x, z, e, baseline="constant")
    truth = [np.log(0.10), 0.6, np.log(0.05), -0.5]
    off = (model.params - truth) / model.standard_errors()
    assert np.all(np.abs(off) < 4), off
    want = rates[z == 1][0, 0] / rates[z == 1][0].sum()
    want *= 1 - np.exp(-5 * rates[z == 1][0].sum())
    lo, hi = model.cb(5, 1, "a", alpha_ci=6e-5)
    assert lo < want < hi


def test_the_logit_recovers_its_coefficients():
    # Draws of the logit by its definition: 6,000 lives, seed 2413.
    rng = np.random.default_rng(2413)
    size = 6000
    z = rng.normal(size=size)
    truth = np.array([[-2.5, 0.5], [-3.0, -0.3]])
    x, e = np.full(size, 10.0), np.full(size, None, dtype=object)
    alive = np.ones(size, dtype=bool)
    for k in range(1, 11):
        w = np.exp(truth[:, 0] + z[:, None] * truth[:, 1])
        u = rng.uniform(size=size) * (1 + w.sum(axis=1))
        now = alive & (u < w.sum(axis=1))
        x[now] = k
        e[now] = np.where(u < w[:, 0], "a", "b")[now]
        alive &= ~now
    model = DiscreteTimeCompetingRisks.fit(
        x, z, e, link="logit", baseline="constant"
    )
    off = (model.params - truth.ravel()) / model.standard_errors()
    assert np.all(np.abs(off) < 4), off


def test_a_fit_that_fisher_scoring_does_not_reach():
    """Data with a maximum on which Fisher scoring did not converge: rows
    of 200 and 300 lives beside single ones. The slope of the likelihood
    written out here is 0 at the fit."""
    d = dict(
        x=np.array([3, 3, 3, 1, 3, 1, 3, 3, 3, 3, 2, 2, 2, 1, 3]),
        n=np.array([3, 3, 3, 3, 1, 300, 2, 3, 300, 2, 3, 1, 1, 3, 200]),
        Z=np.array([1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 0, 2, 2, 1, 0.0]),
    )
    e = [1, 2, 0, 0, 0, 0, 1, 1, 2, 0, 2, 0, 1, 0, 0]
    e = np.array([None, "a", "b"], dtype=object)[e]
    model = DiscreteTimeCompetingRisks.fit(e=e, baseline="log", **d)
    assert model.maximum == "verified"

    def nll(b):
        total = 0.0
        for x, n, z, own in zip(d["x"], d["n"], d["Z"], e):
            for k in range(1, x + 1):
                rate = np.exp(b[0::3] + b[1::3] * np.log(k) + b[2::3] * z)
                S = rate.sum()
                if k == x and own is not None:
                    part = rate["ab".index(own)] / S * -np.expm1(-S)
                    total -= n * np.log(part)
                else:
                    total += n * S
        return total

    assert_allclose(model.neg_ll(), nll(model.params), rtol=1e-12)
    for u in np.eye(6) * 1e-5:
        slope = (nll(model.params + u) - nll(model.params - u)) / 2e-5
        assert abs(slope) < 1e-4


def test_newtons_method_sees_that_it_has_arrived():
    """A cause with rows of 2,000,000 and 30,000 units beside single ones:
    the log-likelihood, -268.5, is what is left of terms of millions, and
    its rounding hid that the search was there: the fit was refused as not
    converged. The maximum is from a search in 60 digits."""
    x = [1, 3, 1, 2, 3, 1, 2, 2, 1, 3, 1]
    e = [2, None, None, 2, None, 2, 1, 2, None, 2, 1]
    n = [3, 1, 3, 1, 1, 3, 2_000_000, 30_000, 2, 2, 3]
    z = [2, 0, 0, 0, 2, 0, 0, 2, 0, 1, 1]
    model = DiscreteTimeCompetingRisks.fit(
        x, z, e, n=n, link="logit", baseline="log"
    )
    assert model.maximum == "verified"
    assert model.neg_ll() == pytest.approx(268.539155, abs=1e-6)
