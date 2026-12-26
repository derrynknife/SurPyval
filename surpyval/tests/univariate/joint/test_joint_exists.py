"""Whether a joint likelihood has a highest point (``joint/_exists.py``): a
marker without noise is refused, on a proof, and otherwise the marker's own
parameters cannot run off."""

import warnings

import numpy as np
import pytest

from surpyval import JointPH, Weibull, WeibullJointAFT, WeibullJointPH
from surpyval.degradation import (
    LinearPath,
    LloydLipowPath,
    QuadraticPath,
    SplinePath,
)
from surpyval.univariate.joint._exists import (
    _near_a_path,
    _powers,
    exists,
    marker_held,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError


def _items(n=20, seed=3):
    """Lifetimes and two-digit paths of ``n`` items, a few censored."""
    rng = np.random.default_rng(seed)
    a = rng.normal(1, 0.3, n).round(2)
    b = rng.normal(0.5, 0.1, n).round(2)
    x = (8 * rng.weibull(1.8, n) + 0.6).round(2)
    return a, b, np.minimum(x, 6.0), (x > 6).astype(int)


def _read(x, level, every=0.5, digits=4):
    """Each item's readings of ``level(item, age)`` to its last age."""
    return [
        {
            float(t): round(float(level(i, t)), digits)
            for t in np.arange(every, last, every)
        }
        for i, last in enumerate(x)
    ]


@pytest.mark.parametrize("fitter", [WeibullJointPH, WeibullJointAFT])
def test_readings_without_noise_are_refused(fitter):
    a, b, x, c = _items()
    markers = _read(x, lambda i, t: a[i] + b[i] * t)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(NoFiniteMaximumError, match="have no noise"):
            fitter.fit(x=x, c=c, markers=markers)


@pytest.mark.parametrize(
    "path, level",
    [
        (QuadraticPath, lambda t: 1 + 0.5 * t - 0.05 * t**2),
        (LloydLipowPath, lambda t: 5 - 1 / t),
        (SplinePath(knots=[2.0, 4.0], boundary=(0.0, 6.0)), lambda t: 2 * t),
    ],
)
def test_so_are_those_of_other_paths(path, level):
    a, _, x, c = _items()
    markers = [
        {
            t: round(float(a[i] + level(t)), 6)
            for t in (0.5, 1.0, 2.0, 4.0, 5.0)
        }
        for i in range(len(x))
    ]
    fitter = JointPH(Weibull, path_model=path)
    with pytest.raises(NoFiniteMaximumError, match="have no noise"):
        fitter.fit(x=np.maximum(x, 5.0), c=c, markers=markers)


def test_a_parameter_that_the_items_share_has_to_be_the_same():
    a, b, x, c = _items()
    kind = (np.arange(len(x)) % 2).astype(float)
    common = JointPH(Weibull, path_model=LinearPath, varying=["a"])
    same = _read(x, lambda i, t: a[i] + 0.5 * t)
    with pytest.raises(NoFiniteMaximumError, match="have no noise"):
        common.fit(x=x, c=c, markers=same)
    # a slope for each kind: a shift of the shared one, or, without the
    # covariate, noise
    each = _read(x, lambda i, t: a[i] + (0.5 + 0.2 * kind[i]) * t)
    with pytest.raises(NoFiniteMaximumError, match="have no noise"):
        common.fit(x=x, c=c, Z=kind[:, None], markers=each)
    assert np.isfinite(common.fit(x=x, c=c, markers=each).neg_ll())


def test_one_marker_of_two_without_noise_is_enough():
    a, b, x, c = _items()
    rng = np.random.default_rng(0)
    exact = _read(x, lambda i, t: a[i] + b[i] * t)
    noisy = _read(x, lambda i, t: b[i] + a[i] * t + rng.normal(0, 0.2))
    fitter = JointPH(
        Weibull, path_model={"one": LinearPath, "two": LinearPath}
    )
    markers = [{"one": m, "two": k} for m, k in zip(noisy, exact)]
    with pytest.raises(NoFiniteMaximumError, match="'two' have no noise"):
        fitter.fit(x=x, c=c, markers=markers)


def test_two_readings_an_item_say_nothing_of_the_noise():
    # a line goes through any two: no item has a reading to spare, and the
    # refusal is not made (whatever the search then makes of them)
    from surpyval.univariate.joint._exists import refuse_noise_free
    from surpyval.univariate.joint._likelihood import JointArrays, Layout

    ages = [np.array([1.0, 2.0])] * 4
    values = [np.array([1.0, 1.5]), np.array([1.2, 1.9])] * 2

    def refused(ages, values):
        n = len(ages)
        none = np.zeros((n, 0))
        arrays = JointArrays.build(
            np.ones(n), np.full(n, 5.0), np.ones(n), np.zeros(n), none,
            ages, values,
        )  # fmt: skip
        try:
            refuse_noise_free(arrays, none, Layout(2, 0, (0, 1)), LinearPath)
        except NoFiniteMaximumError:
            return True
        return False

    assert not refused(ages, values)
    ages, values = list(ages), list(values)
    ages[0], values[0] = np.array([1.0, 2.0, 4.0]), np.array([1.0, 1.5, 2.5])
    assert refused(ages, values)
    values[0] = np.array([1.0, 1.5, 2.5001])
    assert not refused(ages, values)


def _log_likelihood(v, x, c, markers, hazard, grid=4001):
    """The joint log-likelihood of an intercept that varies and a slope that
    does not, by a sum over a fine grid about each item's intercept: ``v`` is
    ``(mu, slope, sd, sigma)``."""
    mu, slope, sd, sigma = v
    log_alpha, beta, zeta = hazard
    u = (np.arange(200) + 0.5) / 200
    out = 0.0
    for last, censored, marker in zip(x, c, markers):
        t = np.array(list(marker))
        left = np.array(list(marker.values())) - slope * t
        n = len(t)
        # the intercept given the readings is normal
        precision = n / sigma**2 + 1 / sd**2
        centre = (left.sum() / sigma**2 + mu / sd**2) / precision
        z = np.linspace(-9, 9, grid)
        a = centre + z / np.sqrt(precision)
        # the readings' own likelihood
        spread = left - left.mean() if n else left
        own = -(n - 1) * np.log(sigma) - 0.5 * np.sum(spread**2) / sigma**2
        total = sd**2 + sigma**2 / n
        own += -0.5 * np.log(total) - 0.5 * (left.mean() - mu) ** 2 / total
        s = last * u
        log_h = np.log(beta) - log_alpha + (beta - 1) * (np.log(s) - log_alpha)
        # H is exp(zeta a) times that of the slope alone
        H = last * np.mean(np.exp(log_h + zeta * slope * s))
        event = np.log(beta) - beta * log_alpha + (beta - 1) * np.log(last)
        event += zeta * (a + slope * last)
        lifetime = -H * np.exp(zeta * a) + (0 if censored else event)
        terms = -0.5 * z**2 + lifetime
        top = terms.max()
        out += own + top + np.log(np.mean(np.exp(terms - top)))
    return out


def test_the_likelihood_does_as_the_proofs_say():
    a, b, x, c = _items(12)
    hazard = (1.8, 1.7, 0.3)
    exact = _read(x, lambda i, t: a[i] + 0.5 * t)
    # without noise it rises by the log of 10 for each reading to spare,
    # each tenth of sigma
    spare = sum(len(m) - 1 for m in exact)
    values = [
        _log_likelihood((1.0, 0.5, 0.3, s), x, c, exact, hazard)
        for s in (1e-3, 1e-4, 1e-5)
    ]
    steps = np.diff(values)
    np.testing.assert_allclose(steps, spare * np.log(10), rtol=1e-2)
    # and with it, it falls each way out that the marker's parameters have
    rng = np.random.default_rng(1)
    noisy = _read(x, lambda i, t: a[i] + 0.5 * t + rng.normal(0, 0.1))
    ways = {
        "mean": lambda k: (1 + k, 0.5, 0.3, 0.1),
        "slope": lambda k: (1.0, 0.5 - k, 0.3, 0.1),
        "spread": lambda k: (1.0, 0.5, 0.3 + k, 0.1),
        "noise": lambda k: (1.0, 0.5, 0.3, 0.1 + k),
        "no noise": lambda k: (1.0, 0.5, 0.3, 0.1 / (1 + k)),
        "spread and mean": lambda k: (1 + k, 0.5, 0.3 + k, 0.1),
        "all": lambda k: (1 + k, 0.5 - k, 0.3 + k, 0.1 + k),
    }
    for name, way in ways.items():
        with np.errstate(all="ignore"):
            out = [
                _log_likelihood(way(k), x, c, noisy, hazard)
                for k in (0.0, 3.0, 30.0, 300.0)
            ]
        assert np.all(np.diff(out) < -1), (name, out)


def test_what_is_known_of_a_fit():
    a, b, x, c = _items(30)
    rng = np.random.default_rng(1)
    noisy = _read(x, lambda i, t: a[i] + b[i] * t + rng.normal(0, 0.1))
    model = WeibullJointPH.fit(x=x, c=c, markers=noisy)
    assert marker_held(model) == (True, "")
    assert exists(model) == (None, "the lifetime's parameters could run off")
    # most items failed before a second reading: their paths are not known
    few = [
        dict(list(m.items())[: 1 if i > 5 else 9]) for i, m in enumerate(noisy)
    ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = WeibullJointPH.fit(x=x, c=c, markers=few)
    held, why = marker_held(model)
    assert not held and "too few items" in why
    model = WeibullJointPH.fit(
        x=x, c=c, markers=noisy, tl=np.full(len(x), 0.1)
    )
    assert marker_held(model) == (False, "late entry or right truncation")


def test_two_stages_go_by_moments_which_need_no_noise():
    a, b, x, c = _items()
    markers = _read(x, lambda i, t: a[i] + b[i] * t)
    model = WeibullJointPH.fit(x=x, c=c, markers=markers, how="two-stage")
    assert model.maximum == "not applicable"
    assert np.all(np.isfinite(model.params))


def test_a_path_of_the_users_own_is_not_judged():
    class Mine(type(LinearPath)):
        """One of the package's, of which nothing else is known."""

    a, b, x, c = _items(30)
    rng = np.random.default_rng(1)
    noisy = _read(x, lambda i, t: a[i] + b[i] * t + rng.normal(0, 0.1))
    fitter = JointPH(Weibull, path_model=Mine())
    held, why = marker_held(fitter.fit(x=x, c=c, markers=noisy))
    assert not held and "not a polynomial" in why
    assert _powers(Mine()) is None


@pytest.mark.parametrize(
    "how, whose", [("MLE", "joint"), ("two-stage", "lifetimes'")]
)
def test_one_failure_age_is_refused_by_either_way(how, whose):
    a, b, _, _ = _items()
    rng = np.random.default_rng(1)
    x = np.full(len(a), 4.0)
    noisy = _read(x, lambda i, t: a[i] + b[i] * t + rng.normal(0, 0.1))
    with pytest.raises(NoFiniteMaximumError, match=f"the {whose} likelihood"):
        WeibullJointPH.fit(x=x, markers=noisy, how=how)


def test_ages_that_a_double_cannot_square_are_not_judged():
    ages, values = np.array([1e200, 2e200, 3e200]), np.array([1.0, 2.0, 3.0])
    with np.errstate(all="ignore"):
        assert not _near_a_path(ages, values, QuadraticPath)
