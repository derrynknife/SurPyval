"""The proof that a PromotionTime fit is the maximum, or that there is none
(``fitters.promotion_time_proof``), against scipy's distributions and a
separate search."""

import warnings

import numpy as np
import pytest
from scipy import stats
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric.fitters import promotion_time_proof
from surpyval.univariate.parametric.fitters.promotion_time_proof import (
    edge_of,
    promotion_coordinates,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

#: F0 by its parameters, from scipy
F0 = {
    "Weibull": lambda a, b: stats.weibull_min(b, scale=a),
    "Rayleigh": lambda s: stats.rayleigh(scale=s),
    "Gamma": lambda a, b: stats.gamma(a, scale=1.0 / b),
    "LogNormal": lambda m, s: stats.lognorm(s, scale=np.exp(m)),
    "InverseGaussian": lambda m, k: stats.invgauss(m / k, scale=k),
}
LINEAR = [name for name in F0 if name != "Weibull"]


def sample(rng, size, late=False):
    """Ages, whether each unit was still running, and entry ages."""
    t = 3.0 * rng.weibull(rng.uniform(0.7, 3.0), size)
    end = rng.uniform(1.5, 8.0)
    never = rng.random(size) < rng.uniform(0.0, 0.6)
    x = np.where(never, end, np.minimum(t, end))
    entry = np.where(rng.random(size) < 0.5, 0.5 * x, 0.0) * late
    return x, (never | (t > end)).astype(int), entry


def by_scipy(name, x, c, entry, params):
    *law, theta = params
    F = F0[name](*law)
    with np.errstate(all="ignore"):
        out = np.sum(np.where(c == 0, np.log(theta) + F.logpdf(x), 0.0))
        out -= theta * np.sum(F.cdf(x) - F.cdf(entry))
    return float(out) if np.isfinite(out) else -np.inf


def highest(name, x, c, entry, starts):
    """The highest log-likelihood found from the ``starts``, in the logs of
    the parameters (but for a LogNormal's ``mu``)."""

    def natural(v):
        out = np.exp(np.clip(v, -40, 40))
        if name == "LogNormal":
            out[0] = v[0]
        return out

    best = -np.inf
    for start in starts:
        res = minimize(
            lambda v: -by_scipy(name, x, c, entry, natural(v)),
            start,
            method="Nelder-Mead",
            options=dict(xatol=1e-7, fatol=1e-10, maxiter=1500),
        )
        best = max(best, -res.fun)
    return best


def quiet_fit(name, *args, **options):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.PromotionTime(getattr(sp, name)).fit(*args, **options)


@pytest.mark.parametrize("name", F0)
def test_every_sample_is_proven_one_way_or_the_other(name):
    rng = np.random.default_rng([20301, list(F0).index(name)])
    seen = {True: 0, False: 0}
    k = 2 if name == "Rayleigh" else 3
    for size in rng.integers(4, 30, 16):
        x, c, entry = sample(rng, int(size))
        if np.unique(x[c == 0]).size < 2:
            continue
        edge = edge_of(
            sp.PromotionTime(getattr(sp, name)), x, c == 0, np.ones(x.size)
        )
        try:
            model = quiet_fit(name, x, c)
        except NoFiniteMaximumError:
            # nothing found is above the law that it tends to
            starts = rng.normal(0.5, 1.0, (4, k))
            found = highest(name, x, c, entry, starts)
            assert found <= edge.log_likelihood + 1e-7
            seen[False] += 1
            continue
        assert model.maximum == "verified"
        assert model.maximum_gap <= PROVEN_WITHIN
        at = by_scipy(name, x, c, entry, model.params)
        assert at == pytest.approx(-model.neg_ll(), abs=1e-6)
        assert at > edge.log_likelihood
        near = np.log(np.abs(model.params))
        if name == "LogNormal":
            near[0] = model.params[0]
        starts = near + rng.normal(0, 0.7, (3, k))
        assert highest(name, x, c, entry, starts) <= at + PROVEN_WITHIN
        seen[True] += 1
    # (every one of the Weibull's here has a maximum: its refusals are next)
    assert seen[True] and (seen[False] or name == "Weibull")


@pytest.mark.parametrize("beta", [0.8, 1.5, 3.0])
def test_a_weibull_with_no_ceiling_in_sight_is_refused(beta):
    """Ages at the quantiles of a power law, whose hazard rises to its end,
    watched until near the last."""
    x = 5.0 * ((np.arange(1, 13) - 0.5) / 12) ** (1.0 / beta)
    c = (np.arange(12) > 10).astype(int)
    dist = sp.PromotionTime(sp.Weibull)
    with pytest.raises(NoFiniteMaximumError, match="a Weibull with alpha"):
        dist.fit(x, c)
    edge = edge_of(dist, x, c == 0, np.ones(12))
    assert edge.slope < 0
    rng = np.random.default_rng(20305)
    starts = rng.normal(0.5, 1.0, (6, 3))
    found = highest("Weibull", x, c, np.zeros(12), starts)
    assert found <= edge.log_likelihood + 1e-7


@pytest.mark.parametrize("name", F0)
def test_the_edge_is_the_law_the_members_tend_to(name):
    """Its log-likelihood is that of members next to it, and its slope the
    rise from them."""
    rng = np.random.default_rng([20302, list(F0).index(name)])
    x, c, entry = sample(rng, 25)
    dist = sp.PromotionTime(getattr(sp, name))
    edge = edge_of(dist, x, c == 0, np.ones(x.size))
    if name == "InverseGaussian":
        lam = float(edge.what.split("lam = ")[1].rstrip(")"))
        levy = stats.levy(scale=lam)
        d = np.sum(c == 0)
        theta = d / np.sum(levy.cdf(x))
        value = np.sum(levy.logpdf(x[c == 0])) + d * np.log(theta) - d
    else:
        plain = sp.Rayleigh if name == "Rayleigh" else sp.Weibull
        value = -plain.fit(x, c).neg_ll()
    assert edge.log_likelihood == pytest.approx(value, abs=1e-5)


@pytest.mark.parametrize("name", LINEAR)
def test_the_likelihood_is_concave_in_the_coordinates(name):
    """Along lines through random members, on failures and running units
    with late entry; and the coordinates go there and back."""
    rng = np.random.default_rng([20303, LINEAR.index(name)])
    dist = sp.PromotionTime(getattr(sp, name))
    known = promotion_coordinates(dist)
    x, c, entry = sample(rng, 30, late=True)
    for _ in range(25):
        ends = []
        for _ in range(2):
            p = np.exp(rng.normal(0.3, 0.5, dist.k))
            t = np.asarray(known.to(p))
            assert np.asarray(known.back(t)) == pytest.approx(p, rel=1e-9)
            ends.append(t)
        line = np.linspace(0, 1, 21)[:, None]
        points = ends[0] + line * (ends[1] - ends[0])
        value = np.array(
            [by_scipy(name, x, c, entry, known.back(t)) for t in points]
        )
        bend = np.diff(value, 2)
        assert np.all(bend <= 1e-9 * (1 + np.max(np.abs(value))))


@pytest.mark.parametrize("name", LINEAR)
def test_late_entry_is_proven_too(name):
    rng = np.random.default_rng([20304, LINEAR.index(name)])
    x, c, entry = sample(rng, 60, late=True)
    c[x == np.max(x)] = 1
    model = quiet_fit(name, x, c, tl=entry)
    at = by_scipy(name, x, c, entry, model.params)
    assert at == pytest.approx(-model.neg_ll(), abs=1e-6)
    if model.maximum == "verified":
        near = np.log(np.abs(model.params))
        if name == "LogNormal":
            near[0] = model.params[0]
        starts = near + rng.normal(0, 0.5, (3, near.size))
        assert highest(name, x, c, entry, starts) <= at + PROVEN_WITHIN
    else:
        assert model.maximum == "no finite maximum"


@pytest.mark.parametrize("spread", [0.3, 1e-2, 1e-4])
def test_the_infinite_mean_edge_with_ages_close_together(spread):
    """Its integrals are too small for a double: against 60 digits."""
    x = 5.0 * (1.0 + spread * np.array([0.0, 0.3, 0.5, 1.0, 1.0]))
    failed = np.array([True, True, True, True, False])
    dist = sp.PromotionTime(sp.InverseGaussian)
    edge = edge_of(dist, x, failed, np.ones(5))
    with mp.workdps(60):
        ages = [mp.mpf(v) for v in x]

        def total(p):
            return sum(
                mp.sqrt(mp.pi / p) * mp.erfc(mp.sqrt(p / v)) for v in ages
            )

        def value(p):
            c = 4 / total(p)
            return (
                4 * mp.log(c)
                - 4
                - sum(p / v + mp.mpf(1.5) * mp.log(v) for v in ages[:4])
            )

        lam = mp.mpf(edge.what.split("lam = ")[1].rstrip(")"))
        p = mp.findroot(lambda p: mp.diff(value, p), lam / 2)
        c = 4 / total(p)
        up = [
            c * (2 * mp.sqrt(v) * mp.exp(-p / v))
            - c * 2 * mp.sqrt(mp.pi * p) * mp.erfc(mp.sqrt(p / v))
            for v in ages
        ]
        slope = (sum(up) - sum(ages[:4])) / (sum(up) + sum(ages[:4]))
        assert edge.log_likelihood == pytest.approx(float(value(p)), abs=1e-6)
    assert edge.slope == pytest.approx(float(slope), rel=1e-5, abs=1e-11)


def test_two_failures_are_enough():
    """A count of the different ages took them for too few for three
    parameters."""
    x, c = [2.0, 2.5, 9.0, 9.0], [0, 0, 1, 1]
    for name in ("Weibull", "Gamma", "LogNormal", "InverseGaussian"):
        assert quiet_fit(name, x, c).maximum == "verified"


def test_zeros_split_off():
    x, c = [2, 2.5, 3, 4, 9, 9, 9], [0, 0, 0, 0, 1, 1, 1]
    for name in F0:
        plain = quiet_fit(name, x, c)
        zeros = quiet_fit(name, [0, 0, *x], [0, 0, *c], zi=True)
        assert plain.maximum == zeros.maximum == "verified"
        assert zeros.f0 == pytest.approx(2 / 9, rel=1e-6)


def test_the_refusal_names_the_law():
    x, c = [1, 2, 3, 4, 5, 5], [0, 0, 0, 0, 0, 1]
    with pytest.raises(NoFiniteMaximumError, match="a Weibull with alpha"):
        sp.PromotionTime(sp.Gamma).fit(x, c)
    with pytest.raises(NoFiniteMaximumError, match="a Rayleigh with sigma"):
        sp.PromotionTime(sp.Rayleigh).fit(x, c)


def test_what_is_not_proven_is_said_to_be_so():
    x, c = [2, 2.5, 3, 4, 6, 9, 9, 9], [0, 0, 0, 0, 0, 1, 1, 1]
    for name in ("LogLogistic", "GeneralizedGamma", "ExpoWeibull"):
        assert quiet_fit(name, x, c).maximum != "verified"
    left = [0, -1, 0, 0, 0, 1, 1, 1]
    assert quiet_fit("Gamma", x, left).maximum == "not proven"
    fixed = {"alpha": 2.0}
    assert quiet_fit("Gamma", x, c, fixed=fixed).maximum == "not proven"


@pytest.mark.parametrize(
    "x, n, slope, shape, above",
    [
        ([2.35, 4.73, 5.15], [20, 297, 150], -0.0050, 20.96, 6.576),
        ([3, 4, 79, 104], [3, 5, 159, 176], -0.0086, 6.36, 5.015),
        (
            [1.004, 1.008, 1.892, 2.067],
            [8, 22, 403, 125],
            -0.0016,
            21.15,
            8.376,
        ),
    ],
)
def test_a_weibull_can_have_its_best_answer_at_another_shape(
    x, n, slope, shape, above
):
    """A few early failures and many late ones: from the best Weibull the
    likelihood does not rise, and at the shape of the late ones there is a
    maximum far above it. The last ages are of units still running."""
    x, n = np.array(x), np.array(n, dtype=float)
    failed = np.arange(x.size) < x.size - 1
    law = sp.PromotionTime(sp.Weibull)
    edge = promotion_time_proof.edge_of(law, x, failed, n)
    assert edge.slope == pytest.approx(slope, abs=1e-4)
    assert not promotion_time_proof.weibull_has_none(x, failed, n)
    model = law.fit(x, (~failed).astype(int), n.astype(int))
    assert model.maximum == "verified"
    assert model.params[1] == pytest.approx(shape, abs=0.01)
    assert -model.neg_ll() - edge.log_likelihood == pytest.approx(
        above, abs=1e-3
    )


def test_a_best_answer_next_to_the_weibull_is_found():
    """2e-5 above where the search stopped, which said that there is none."""
    x = [6.46, 9.56, 2.13, 12.81, 8.75, 2.5, 3.28, 18.45, 4.65, 11.64]
    x += [9.21, 16.91, 5.95, 1.36, 12.54, 10.24, 9.57, 11.87, 7.52, 6.0]
    x += [21.43, 7.82, 17.19, 13.37, 2.48, 9.28, 7.52, 12.57, 2.69, 2.44]
    x += [6.36, 6.89, 7.16, 9.82, 4.97, 8.21, 8.21, 9.98, 2.64, 7.7]
    running = [0, 2, 6, 7, 15, 18, 19, 22, 27, 28, 30, 32, 33, 36]
    c = [int(i in running) for i in range(40)]
    model = sp.PromotionTime(sp.Weibull).fit(x, c)
    assert model.maximum == "verified"
    assert -model.neg_ll() == pytest.approx(-86.284764, abs=1e-6)


@pytest.mark.parametrize(
    "latency", ["Weibull", "Gamma", "LogNormal", "Rayleigh", "InverseGaussian"]
)
def test_a_member_above_the_edge_is_given_where_the_slope_says_so(latency):
    law = sp.PromotionTime(getattr(sp, latency))
    rng = np.random.default_rng(3)
    seen = 0
    while seen < 3:
        x, failed = 300.0 * rng.weibull(1.6, 30), rng.random(30) < 0.6
        edge = promotion_time_proof.edge_of(law, x, failed, np.ones(30))
        if edge.slope < 1e-3:
            continue
        seen += 1
        data = sp.SurpyvalData(x, (~failed).astype(int))
        member = promotion_time_proof.member_above(law, data, edge)
        above = -law._neg_ll_func(data, *member, 0.0, 0.0, 1.0)
        assert above > edge.log_likelihood


def test_a_best_answer_that_no_double_holds_is_not_denied():
    """Its theta is past 1e308. That there is none was said of it, though
    the slope at the Weibull proves one."""
    x = [8.03, 3.37, 11.22, 28.69, 15.68, 4.23, 1.85, 2.2, 11.0, 19.7]
    x += [1.94, 8.03, 7.01, 4.95, 14.18]
    c = [int(i in (2, 5, 7, 11, 12, 14)) for i in range(15)]
    with pytest.warns(UserWarning, match="There is a best answer, and this"):
        model = sp.PromotionTime(sp.LogNormal).fit(x, c)
    assert model.maximum == "unverified"
    # (looked for from other starts, and no curvature is read where it ended)
    assert model.to_dict()["stopped_short"] == "unbeaten"
    with pytest.warns(UserWarning, match="did not reach the maximum of its"):
        assert np.isnan(model.param_cb("theta", method="wald")).all()
    assert model.maximum_exists is True
