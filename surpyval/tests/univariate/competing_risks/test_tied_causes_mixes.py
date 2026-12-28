"""
Random mixes of causes that have masses (counts, a mass at 0, exact times,
fixed shares) and continuous ones, against a reference that steps through
the instants without the package's incidence code: at an instant the
discrete hazards add, between them the continuous hazards are integrated.
"""

import json
import warnings

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import geom, poisson

from surpyval import (
    CustomDistribution,
    ExactEventTime,
    FixedEventProbability,
    Geometric,
    Poisson,
    Weibull,
)
from surpyval.univariate.competing_risks import ParametricCompetingRisks
from surpyval.univariate.competing_risks.parametric.parametric_competing_risks import (  # noqa: E501
    _at_a_block,
)
from surpyval.univariate.parametric.parametric import Parametric

T = np.array([0.0, 0.5, 1.0, 2.0, 2.5, 3.0, 4.0, 6.0, 9.0, 18.0])


class Reference:
    """One cause: its discrete hazard at an instant, and its continuous
    cumulative hazard and hazard."""

    def __init__(self, kind, *args):
        self.kind, self.args = kind, args

    def model(self):
        if self.kind == "geometric":
            p, gamma, f0 = self.args
            return Geometric.from_params(
                [p], gamma=gamma or None, f0=f0 or None
            )
        if self.kind == "poisson":
            mu, gamma = self.args
            return Poisson.from_params([mu], gamma=gamma or None)
        if self.kind == "weibull":
            a, b, f0 = self.args
            return Weibull.from_params([a, b], f0=f0 or None)
        if self.kind == "exact":
            return ExactEventTime.from_params(list(self.args))
        return FixedEventProbability.from_params(list(self.args))

    def h(self, t):
        if self.kind == "geometric":
            p, gamma, f0 = self.args
            if t == 0 and f0:
                return f0
            k = t - gamma
            return p if k >= 1 and k == np.floor(k) else 0.0
        if self.kind == "poisson":
            mu, gamma = self.args
            k = t - gamma
            if k < 0 or k != np.floor(k):
                return 0.0
            return float(poisson.pmf(k, mu) / poisson.sf(k - 1, mu))
        if self.kind == "weibull":
            return self.args[2] if t == 0 else 0.0
        if self.kind == "exact":
            return 1.0 if t == self.args[0] else 0.0
        return self.args[0] if t == 0 else 0.0

    def H(self, t):
        if self.kind != "weibull":
            return 0.0
        return (t / self.args[0]) ** self.args[1]

    def rate(self, t):
        if self.kind != "weibull":
            return 0.0
        a, b, _ = self.args
        return (b / a) * (t / a) ** (b - 1)


def reference(causes, times):
    """``(cif, S, step)`` at the times: one column a cause, the all-cause
    survival, and the step of ``ff`` there."""
    instants = sorted(
        set(np.arange(0.0, max(times) + 1))
        | {c.args[0] for c in causes if c.kind == "exact"}
        | set(times)
    )
    survival, total, previous = 1.0, np.zeros(len(causes)), 0.0
    found = {}
    for t in instants:
        if t > previous and survival > 0:
            base = [c.H(previous) for c in causes]

            def left(u):
                gone = sum(c.H(u) - b for c, b in zip(causes, base))
                return survival * np.exp(-gone)

            for k, c in enumerate(causes):
                if c.kind == "weibull":
                    total[k] += quad(
                        lambda u: left(u) * c.rate(u),
                        previous,
                        t,
                        epsabs=1e-13,
                        epsrel=1e-12,
                    )[0]
            survival = left(t)
        h = np.array([c.h(t) for c in causes])
        step = survival * min(h.sum(), 1.0)
        if h.sum() > 0:
            total = total + step * h / h.sum()
            survival -= step
        found[t] = (total.copy(), survival, step)
        previous = t
    cif, S, step = zip(*(found[t] for t in times))
    return np.array(cif), np.array(S), np.array(step)


def draw_cause(rng):
    kind = rng.choice(["geometric", "poisson", "weibull", "exact", "fixed"])
    if kind == "geometric":
        gamma = float(rng.integers(0, 3))
        f0 = rng.uniform(0.05, 0.3) if rng.uniform() < 0.4 else 0.0
        return Reference(kind, rng.uniform(0.05, 0.5), gamma, f0)
    if kind == "poisson":
        return Reference(
            kind, rng.uniform(0.5, 4.0), float(rng.choice([0, 0, 3]))
        )
    if kind == "weibull":
        f0 = rng.uniform(0.05, 0.3) if rng.uniform() < 0.5 else 0.0
        return Reference(kind, rng.uniform(3, 15), rng.uniform(1, 3), f0)
    if kind == "exact":
        return Reference(kind, float(rng.choice([2.0, 2.5, 3.0, 5.0])))
    return Reference(kind, rng.uniform(0.05, 0.3))


def mixes(number):
    rng = np.random.default_rng(1)
    out = []
    while len(out) < number:
        causes = [draw_cause(rng) for _ in range(rng.integers(2, 5))]
        # (the shares at 0 of all of them cannot pass 1)
        if sum(c.h(0.0) for c in causes if c.kind != "poisson") < 1:
            out.append(causes)
    return out


def assembled(causes):
    return ParametricCompetingRisks.from_fitted(
        {k: c.model() for k, c in enumerate(causes)}
    )


@pytest.mark.parametrize("number", range(8))
def test_random_mixes(number):
    for causes in mixes(80)[number::8]:
        label = [(str(c.kind), np.round(c.args, 3).tolist()) for c in causes]
        cif, S, step = reference(causes, T)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The causes' discrete hazards")
            model = assembled(causes)
            found = np.column_stack([model.cif(T, k) for k in model.causes])
            np.testing.assert_allclose(found, cif, atol=2e-8, err_msg=label)
            np.testing.assert_allclose(
                model.sf(T), S, atol=1e-10, err_msg=label
            )
            np.testing.assert_allclose(
                found.sum(axis=1), model.ff(T), atol=2e-8, err_msg=label
            )
            instant = np.array([any(c.h(t) > 0 for c in causes) for t in T])
            np.testing.assert_allclose(
                model.df(T)[instant],
                step[instant],
                atol=1e-10,
                err_msg=label,
            )


def test_random_draws_of_mixes():
    size = 20_000
    for causes in mixes(12):
        _, S, _ = reference(causes, T)
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "The causes' discrete hazards")
            drawn = assembled(causes).random(size, random_state=1)["x"]
        share = np.array([np.mean(drawn > t) for t in T])
        four = 4 * np.sqrt(S * (1 - S) / size) + 1e-9
        assert np.all(np.abs(share - S) <= four), (share, S)


def two_causes(x, e, dist):
    return ParametricCompetingRisks.fit(x, e, dist=dist)


@pytest.mark.parametrize(
    "second, dist",
    [
        (lambda rng, n: geom.rvs(0.4, size=n, random_state=rng), Geometric),
        (lambda rng, n: poisson.rvs(2.0, size=n, random_state=rng), Poisson),
    ],
)
def test_wald_against_the_bootstrap_at_a_shared_count(second, dist):
    """200 failures, two causes with many at one count: the covariance has
    the terms between causes."""
    rng = np.random.default_rng(1)
    a = rng.geometric(0.5, 200)
    b = second(rng, 200)
    x = np.minimum(a, b).astype(float)
    # (a unit that both would take at one count fails of either)
    first = (a < b) | ((a == b) & (rng.uniform(size=200) < 0.5))
    e = np.where(first, "a", "b")
    model = two_causes(x, e, {"a": Geometric, "b": dist})
    assert np.abs(model.covariance()[0, 1]) > 0
    for kwargs in (
        {"on": "sf", "x": 2.0},
        {"on": "cif", "x": 2.0, "event": "a"},
        {"on": "cif", "x": 6.0, "event": "b"},
    ):
        wald = np.ravel(model.cb(**kwargs))
        boot = np.ravel(
            model.cb(method="bootstrap", n_boot=600, random_state=1, **kwargs)
        )
        assert np.diff(wald)[0] == pytest.approx(np.diff(boot)[0], rel=0.15)


def test_a_cause_on_counts_asks_for_a_block_at_once(monkeypatch):
    """The other cause's survival was asked for one count a call, 256 of
    them for each block of the sum."""
    model = ParametricCompetingRisks.from_fitted(
        {"a": Geometric.from_params([0.5]), "b": Poisson.from_params([2.0])}
    )
    want = model.cif([2.0, 6.0], "a")
    calls = []
    own = Parametric.sf

    def counted(self, *args, **kwargs):
        calls.append(self)
        return own(self, *args, **kwargs)

    monkeypatch.setattr(Parametric, "sf", counted)
    np.testing.assert_array_equal(model.cif([2.0, 6.0], "a"), want)
    assert 0 < len(calls) < 30


def test_a_law_of_the_users_own_is_asked_for_one_time_at_a_time():
    """It was asked for a block of counts, which a law written for one time
    cannot take, and one that looks at all it is asked can answer wrongly."""
    asked = []

    def hazard(x, a):
        asked.append(np.size(x))
        if x < 4:
            return x / a
        return 4 / a + 2 * (x - 4) / a

    own = CustomDistribution("Bend", hazard, ["a"], ((0, None),), (0, np.inf))
    model = ParametricCompetingRisks.from_fitted(
        {"a": Geometric.from_params([0.3]), "b": own.from_params([10.0])}
    )
    # by hand: the units that fail of "a" at each count, of those left by "b"
    k = np.arange(1.0, 16.0)
    left = np.exp(-np.where(k < 4, k / 10, 0.4 + (k - 4) / 5))
    by = np.cumsum(0.3 * 0.7 ** (k - 1) * left)
    np.testing.assert_allclose(
        model.cif([1, 3, 7, 15], "a"), by[[0, 2, 6, 14]], rtol=1e-12
    )
    # (its quantile tries whether it takes 9 times together, and lets it be)
    assert max(asked) < 256


def test_a_function_set_on_a_law_is_asked_for_one_time_at_a_time(monkeypatch):
    one_a_call = object()
    law = Weibull.from_params([10.0, 2.0])
    assert _at_a_block(law, one_a_call) is not one_a_call
    monkeypatch.setattr(law.dist, "sf", lambda x, *p: x, raising=False)
    assert _at_a_block(law, one_a_call) is one_a_call


def test_a_restored_model_keeps_the_terms_between_causes():
    x = np.array([1.0, 2, 1, 3, 2, 4] * 20)
    e = np.array(["a", "b"] * 60)
    model = two_causes(x, e, Geometric)
    assert model.covariance()[0, 1] < 0
    restored = ParametricCompetingRisks.from_dict(
        json.loads(json.dumps(model.to_dict()))
    )
    for other in (
        restored,
        ParametricCompetingRisks.from_dict(restored.to_dict()),
    ):
        np.testing.assert_allclose(other.covariance(), model.covariance())


def test_separate_studies_of_one_size_are_independent():
    rng = np.random.default_rng(1)
    fits = {}
    for k, share in (("a", 0.3), ("b", 0.4)):
        x = np.where(
            rng.uniform(size=100) < share, 0.0, 10 * rng.weibull(2, 100)
        )
        fits[k] = Weibull.fit(x, zi=True)
    model = ParametricCompetingRisks.from_fitted(fits)
    cov = model.covariance()
    assert np.all(cov[:3, 3:] == 0)


def test_a_term_that_cannot_be_formed_is_said():
    rng = np.random.default_rng(1)
    a, b = rng.geometric(0.3, (2, 200)).astype(float)
    x = np.minimum(a, b)
    model = two_causes(x, np.where(a <= b, "a", "b"), Geometric)
    stored = model.to_dict()
    del stored["at_risk"]
    with pytest.warns(UserWarning, match="cannot be formed"):
        cov = ParametricCompetingRisks.from_dict(stored).covariance()
    assert cov[0, 1] == 0


def test_lr_is_refused_where_causes_share_a_count():
    x = np.array([1.0, 2, 1, 3, 2, 4] * 20)
    e = np.array(["a", "b"] * 60)
    model = two_causes(x, e, Geometric)
    for call in (
        lambda: model.cb(2.0, "a", method="lr"),
        lambda: model.cb(2.0, on="sf", method="lr"),
        lambda: model.quantile_cb(0.5, method="lr"),
    ):
        with pytest.raises(ValueError, match="method='bootstrap'"):
            call()
    # one cause's own net function is its own model's
    assert np.all(np.isfinite(model.cb(2.0, "a", on="sf", method="lr")))


def test_quantile_bounds_on_counts_have_a_width():
    x = np.array([1.0, 1, 1, 2, 2, 3, 4, 5, 2, 1, 3, 8])
    e = np.array(["a", "b"] * 6)
    model = two_causes(x, e, Geometric)
    out = model.quantile_cb([0.5, 0.9])
    assert np.all(out[:, 0] <= model.qf([0.5, 0.9]))
    assert np.all(out[:, 1] > out[:, 0])
    np.testing.assert_array_equal(out, np.round(out))
    for p, (low, high) in zip([0.5, 0.9], out):
        assert model.cb(low, on="ff")[1] >= p > model.cb(low - 1, on="ff")[1]
        assert model.cb(high, on="ff")[0] >= p > model.cb(high - 1, on="ff")[0]


@pytest.mark.parametrize("gamma", [0.1, 0.3, 0.5])
def test_an_offset_between_counts_is_refused(gamma):
    # (4.1 - 0.1 is under 4 in doubles, and the count would be missed)
    with pytest.raises(ValueError, match="whole number"):
        ParametricCompetingRisks.from_fitted(
            {
                "a": Geometric.from_params([0.4], gamma=gamma),
                "b": Weibull.from_params([6, 1.7]),
            }
        )


def test_times_between_counts_beside_a_cause_on_counts():
    with pytest.raises(ValueError, match="DOWN to the count"):
        two_causes(
            [1.0, 2.5, 3.0, 4.7, 5.0, 2.0],
            ["a", "b", "a", "b", "a", None],
            {"a": Geometric, "b": Weibull},
        )


def test_an_exact_time_beside_a_weibull():
    # past the exact time the incidence of the Weibull does not move
    model = ParametricCompetingRisks.from_fitted(
        {
            "w": Weibull.from_params([13.92, 1.5]),
            "x": ExactEventTime.from_params([5.0]),
        }
    )
    at_5 = 1 - np.exp(-((5 / 13.92) ** 1.5))
    np.testing.assert_allclose(model.cif([18.12, 30.0], "w"), at_5, rtol=1e-12)
