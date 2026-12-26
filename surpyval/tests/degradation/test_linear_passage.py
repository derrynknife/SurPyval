"""The exact failure-time law of a straight-line path with normal
parameters, against draws of the parameters pushed through the path."""

import json

import numpy as np
import pytest
from scipy.special import ndtr

from surpyval.degradation import DegradationAnalysis
from surpyval.degradation._linear_passage import linear_passage
from surpyval.degradation.path_models import (
    ExponentialPath_,
    LinearPath_,
    LloydLipowPath_,
    LogarithmicPath_,
)
from surpyval.degradation.rul import InducedFailureDistribution

PATHS = {
    "linear": LinearPath_(),
    "logarithmic": LogarithmicPath_(),
    "lloyd-lipow": LloydLipowPath_(),
}
# mean, covariance and threshold: a rate far from 0; near 0, with starts on
# both sides; falling; perfectly correlated; one parameter shared by all
CASES = {
    "clear": ([1.0, 3.0], [[0.2, 0.0], [0.0, 0.3]], 4.0),
    "mixed": ([1.0, 0.5], [[1.0, 0.3], [0.3, 1.0]], 2.0),
    "falling": ([5.0, -1.0], [[1.0, 0.2], [0.2, 0.5]], 1.0),
    "singular": ([1.0, 0.5], [[1.0, 1.0], [1.0, 1.0]], 2.0),
    "one start": ([1.0, 0.5], [[0.0, 0.0], [0.0, 1.0]], 2.0),
    "one rate": ([1.0, 0.5], [[1.0, 0.0], [0.0, 0.0]], 2.0),
}


def _drawn(path, mean, cov, threshold, side, n=200_000):
    """Failure times by the package's rule, from draws."""
    values, vectors = np.linalg.eigh(np.array(cov))
    z = np.random.default_rng(7).standard_normal((n, 2))
    root = vectors * np.sqrt(np.maximum(values, 0.0))
    theta = np.array(mean) + z @ root.T
    with np.errstate(all="ignore"):
        t = np.asarray(path.inv_path(threshold, *theta.T), dtype=float)
    reaches = np.isfinite(t) & (t > 0)
    failed = side * (path.path(1.0, *theta.T) - threshold) >= 0
    return np.where(reaches, t, np.where(failed, 0.0, np.inf))


@pytest.mark.parametrize("side", [1.0, -1.0])
@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("name", list(PATHS))
def test_the_law_is_that_of_the_draws(name, case, side):
    mean, cov, threshold = CASES[case]
    law = linear_passage(PATHS[name], mean, cov, threshold, side)
    times = _drawn(PATHS[name], mean, cov, threshold, side)
    at = np.array([0.0, 0.01, 0.5, 1.0, 2.0, 5.0, 100.0])
    want = np.mean(times[:, None] <= at, axis=0)
    got = law.ff(at)
    se = np.sqrt(np.maximum(got * (1 - got), 1e-6) / times.size)
    assert np.all(np.abs(got - want) < 4.5 * se)
    assert abs(law.never - np.mean(np.isinf(times))) < 4.5 * np.sqrt(
        max(law.never * (1 - law.never), 1e-6) / times.size
    )
    assert law.started == got[0]


@pytest.mark.parametrize("name", list(PATHS))
def test_the_quantiles_invert_the_law(name):
    mean, cov, threshold = CASES["mixed"]
    law = linear_passage(PATHS[name], mean, cov, threshold, 1.0)
    p = np.linspace(law.started, 1 - law.never, 12)[1:-1]
    np.testing.assert_allclose(law.ff(law.qf(p)), p, atol=1e-12)
    ends = law.qf([law.started / 2, 1 - law.never / 2, np.nan])
    assert ends[0] == 0.0 and np.isposinf(ends[1]) and np.isnan(ends[2])
    far = law.ff([-1.0, np.inf, np.nan])
    assert far[0] == 0.0 and np.isnan(far[2])
    assert far[1] == pytest.approx(1 - law.never, abs=1e-15)


def test_the_law_with_one_start_is_that_of_the_rate():
    # T = 1 / b with b ~ N(3, 0.3**2): P(T <= t) = P(b >= 1 / t)
    law = linear_passage(LinearPath_(), [1.0, 3.0], [[0, 0], [0, 0.09]], 2, 1)
    t = np.array([0.25, 0.3, 0.35, 0.5])
    np.testing.assert_allclose(
        law.ff(t), ndtr((3.0 - 1.0 / t) / 0.3), atol=1e-8
    )


def test_what_the_law_does_not_cover():
    cov = [[1.0, 0.0], [0.0, 1.0]]
    assert linear_passage(ExponentialPath_(), [1, 1], cov, 2, 1) is None
    none = [[0.0, 0.0], [0.0, 0.0]]
    assert linear_passage(LinearPath_(), [1, 1], none, 2, 1) is None


def _model():
    rng = np.random.default_rng(1)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
    b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    y = a + b * x + rng.normal(0, 3.0, x.size)
    return DegradationAnalysis.fit(x, y, i, threshold=450)


def test_a_prediction_does_not_depend_on_the_seed():
    """Its median and interval were those of 10,000 draws."""
    model = _model()
    unit = ([100.0, 200.0, 300.0], [42.0, 71.0, 99.0])
    one = model.predict_rul(*unit, random_state=0)
    two = model.predict_rul(*unit, n_samples=50, random_state=1)
    assert one.failure_time == two.failure_time
    assert one.rul_interval == two.rul_interval
    assert not np.array_equal(one.samples[:50], two.samples)
    ends = np.quantile(one.samples, [0.5, 0.025, 0.975])
    np.testing.assert_allclose(
        [one.failure_time, *one.failure_time_interval], ends, rtol=0.005
    )
    assert one.rul == one.failure_time - 300.0


def test_a_restored_induced_life_has_the_exact_share_that_never_fails():
    law = linear_passage(LinearPath_(), *CASES["mixed"], 1.0)
    times = np.array([1.0, 2.0, np.inf])
    one = InducedFailureDistribution(times, 2.0, "Linear", law=law, rate=2.0)
    assert one.prob_never_fails == law.never != 1 / 3
    again = InducedFailureDistribution.from_dict(
        json.loads(json.dumps(one.to_dict()))
    )
    assert again.prob_never_fails == law.never
    # on a clock that runs twice as fast, everything comes twice as soon
    assert again.ff(3.0) == law.ff([6.0])[0]
    assert again.median() == law.qf([0.5])[0] / 2.0


def test_only_an_exact_life_writes_its_law_and_only_a_clock_its_rate():
    # A life of draws alone writes what it did before there were laws, and
    # a dictionary from then is read as one.
    times = np.array([1.0, 2.0, np.inf])
    saved = InducedFailureDistribution(times, 2.0, "Power").to_dict()
    assert not {"law", "rate"} & set(saved)
    old = InducedFailureDistribution.from_dict(saved)
    assert old.prob_never_fails == 1 / 3
    law = linear_passage(LinearPath_(), *CASES["mixed"], 1.0)
    exact = InducedFailureDistribution(times, 2.0, "Linear", law=law)
    assert "law" in exact.to_dict() and "rate" not in exact.to_dict()
    clock = InducedFailureDistribution(times, 2.0, "Linear", law=law, rate=2.0)
    assert clock.to_dict()["rate"] == 2.0


def test_the_induced_life_does_not_depend_on_the_seed():
    model = _model()
    one = model.induced_life(random_state=0)
    two = model.induced_life(50, random_state=1)
    t = np.array([1200.0, 1500.0])
    np.testing.assert_array_equal(one.ff(t), two.ff(t))
    assert one.median() == two.median()
    drawn = np.mean(one.samples[:, None] <= t, axis=0)
    np.testing.assert_allclose(one.ff(t), drawn, atol=0.02)
    saved = json.loads(json.dumps(one.to_dict()))
    again = InducedFailureDistribution.from_dict(saved)
    np.testing.assert_array_equal(again.ff(t), one.ff(t))
    assert again.median() == one.median()
    # one saved before the law was is read as the draws it holds
    del saved["law"]
    old = InducedFailureDistribution.from_dict(saved)
    np.testing.assert_allclose(old.ff(t), drawn)
