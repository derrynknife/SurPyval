"""A change of a covariate path that comes and goes between the times the
quadrature reads it at: a call along the path that missed one says so, and
answers as it did."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import CovariatePath
from surpyval.tests._helpers import no_warnings
from surpyval.univariate.regression import tvc_path


@pytest.fixture(scope="module")
def models():
    rng = np.random.default_rng(0)
    Z = rng.uniform(0, 1, (200, 1))
    x = 100 * rng.weibull(2, 200) * np.exp(-0.5 * Z[:, 0])
    return {
        name: no_warnings(getattr(sp, name).fit, x, Z)
        for name in ("WeibullPH", "WeibullPO", "WeibullAFT", "ExponentialAH")
    }


def pulse(t):
    # 0.3 long in a time of 80 or more
    return np.where((t > 33.3) & (t <= 33.6), 3.2, 0.2)


CALLS = {
    "Hf_tvc": lambda m, path: m.Hf_tvc([20.0, 80.0], path),
    "Hf_tvc[start]": lambda m, path: m.Hf_tvc([20.0, 80.0], path, start=10.0),
    "sf_tvc": lambda m, path: m.sf_tvc(80.0, path),
    "sf_tvc[given]": lambda m, path: m.sf_tvc([60.0, 80.0], path, given=9.0),
    "cb_tvc": lambda m, path: m.cb_tvc([20.0, 80.0], path),
    "qf_tvc": lambda m, path: m.qf_tvc([0.1, 0.6], path),
    "mean_tvc": lambda m, path: m.mean_tvc(path),
}


def called(f, *args):
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        out = f(*args)
    return out, [r for r in rec if "change briefly" in str(r.message)]


@pytest.mark.parametrize("call", CALLS)
def test_a_missed_pulse_is_said_once(models, call):
    model, path = models["WeibullPH"], CovariatePath.from_callable(pulse)
    if call == "mean_tvc":
        # (its own many readings find the first pulse)
        path = CovariatePath.from_callable(
            lambda t: np.where((t > 52) & (t <= 52.15), 3.2, 0.2)
        )
    out, said = called(CALLS[call], model, path)
    assert len(said) == 1 and said[0].category is RuntimeWarning
    assert "breakpoints=" in str(said[0].message)
    assert said[0].filename == __file__
    # The answer is the one given without the check
    unchecked = tvc_path.without_check(path)
    np.testing.assert_array_equal(CALLS[call](model, unchecked), out)


@pytest.mark.parametrize(
    "name", ["WeibullPH", "WeibullPO", "WeibullAFT", "ExponentialAH"]
)
def test_the_warning_has_the_hazard_with_the_pulse(models, name, monkeypatch):
    seen = []
    monkeypatch.setattr(
        tvc_path, "warn_brief_change", lambda *args: seen.append(args)
    )
    model = models[name]
    missed = model.Hf_tvc(80.0, CovariatePath.from_callable(pulse))
    listed = CovariatePath.from_callable(pulse, breakpoints=[33.3, 33.6])
    exact = model.Hf_tvc(80.0, listed)
    ((what, found, read),) = seen
    assert (what, found) == ("the cumulative hazard to t = 80", missed)
    assert read == pytest.approx(exact, rel=1e-9)
    assert abs(exact - missed) > 1e-3 * missed


def test_a_pulse_beside_listed_breakpoints_or_in_each_period(models):
    model = models["WeibullPH"]
    for path in (
        CovariatePath.from_callable(pulse, breakpoints=[70.0]),
        CovariatePath.from_callable(
            lambda t: np.where((t > 9.3) & (t <= 9.4), 3.2, 0.2), period=24
        ),
    ):
        assert len(called(model.sf_tvc, 800.0, path)[1]) == 1


@pytest.mark.parametrize(
    "path",
    [
        CovariatePath.from_callable(lambda t: 0.5 + 0.4 * np.sin(t / 7)),
        CovariatePath.from_callable(lambda t: np.minimum(t, 41.7) / 50),
        CovariatePath.from_callable(lambda t: np.where(t > 37.3, 0.9, 0.1)),
        CovariatePath.from_callable(pulse, breakpoints=[33.3, 33.6]),
        CovariatePath.from_callable(
            lambda t: 0.5 - 0.5 * np.cos(2 * np.pi * t / 24), period=24
        ),
        CovariatePath.from_points([0, 33.3, 33.3, 33.6], [0.2, 0.2, 3.2, 0.2]),
    ],
    ids=["smooth", "kink", "jump", "pulse listed", "cycle", "points"],
)
def test_an_ordinary_path_says_nothing(models, path):
    for model in models.values():
        for call in ("Hf_tvc", "sf_tvc[given]", "cb_tvc", "qf_tvc"):
            assert not called(CALLS[call], model, path)[1]
    assert not called(CALLS["mean_tvc"], models["WeibullPH"], path)[1]


def test_a_mean_that_found_the_pulse_says_nothing(models):
    # One reading of the path to the end of the mean misses this pulse, but
    # the mean reads it at many more times, and is right.
    model, found = models["WeibullPH"], CovariatePath.from_callable(pulse)
    listed = CovariatePath.from_callable(pulse, breakpoints=[33.3, 33.6])
    mean, said = called(model.mean_tvc, found)
    assert mean == pytest.approx(model.mean_tvc(listed), rel=1e-9)
    assert not said


class Counted:
    """A function of time that counts the times it is asked for."""

    def __init__(self, func):
        self.func, self.n = func, 0

    def __call__(self, t):
        self.n += np.size(t)
        return self.func(t)

    def reads_of(self, f, *args):
        self.n = 0
        f(*args)
        return self.n


def test_issue_2043_the_check_reads_no_time_twice(models):
    # The check needs 256 panels of 15 nodes and 2 ends, 4,352 times. It
    # took 5,300, and 39,000 along a path that repeats, at each call.
    model = models["WeibullPH"]
    for func, period in (
        (lambda t: 0.5 + 0.4 * np.sin(t / 7), None),
        (lambda t: 0.5 - 0.5 * np.cos(2 * np.pi * t / 24), 24),
    ):
        counted = Counted(func)
        path = CovariatePath.from_callable(counted, period=period)
        own = counted.reads_of(
            model.Hf_tvc, [20.0, 800.0], tvc_path.without_check(path)
        )
        first = counted.reads_of(model.Hf_tvc, [20.0, 800.0], path)
        assert 4000 < first - own < 5150
        # A further call to the same time asks for none again.
        again = counted.reads_of(model.sf_tvc, [20.0, 800.0], path)
        assert again - own < 50


def test_issue_2043_a_function_that_changed_is_read_again(models):
    # What the check keeps of the path is dropped when the function gives
    # other values: no warning of a change that is not there, and a pulse
    # that is there now is found.
    model = models["WeibullPH"]
    now = {"level": 0.2, "pulse": 0.0}

    def func(t):
        inside = (t > 33.3) & (t <= 33.6)
        return now["level"] + now["pulse"] * inside

    path = CovariatePath.from_callable(func)
    assert not called(model.Hf_tvc, 80.0, path)[1]
    now["level"] = 0.7
    assert not called(model.Hf_tvc, 80.0, path)[1]
    now.update(level=0.2, pulse=3.0)
    assert len(called(model.Hf_tvc, 80.0, path)[1]) == 1


@pytest.mark.parametrize("period", [None, 24])
@pytest.mark.parametrize("call", CALLS)
def test_issue_2043_a_variable_changed_between_calls_warns_of_nothing(
    models, call, period
):
    # The warning quoted the hazard along the path as it was: along one that
    # repeats, whose reads are not noted, and from ``cb_tvc``, which reads
    # the path on after its check.
    model, now = models["WeibullPH"], {"level": 0.2}
    path = CovariatePath.from_callable(
        lambda t: now["level"] * (1 + np.sin(2 * np.pi * t / 24)),
        period=period,
    )
    for level in (0.2, 0.9, 0.5):
        now["level"] = level
        out, said = called(CALLS[call], model, path)
        assert not said
        fresh = tvc_path.without_check(path)
        np.testing.assert_array_equal(CALLS[call](model, fresh), out)


@pytest.mark.parametrize("period", [None, 80.0])
def test_issue_2043_a_pulse_taken_away_is_not_warned_of(models, period):
    # A few times asked again cannot show it: the path is read anew before
    # anything is said.
    model, now = models["WeibullPH"], {"pulse": 3.0}

    def func(t):
        return 0.2 + now["pulse"] * ((t > 33.3) & (t <= 33.6))

    path = CovariatePath.from_callable(func, period=period)
    assert len(called(model.Hf_tvc, 80.0, path)[1]) == 1
    now["pulse"] = 0.0
    assert not called(model.Hf_tvc, 80.0, path)[1]


def test_issue_2043_the_warning_names_a_jump_too(models):
    path = CovariatePath.from_callable(pulse)
    said = called(models["WeibullPH"].Hf_tvc, 80.0, path)[1]
    assert "seems to jump, or to change briefly" in str(said[0].message)


def test_a_path_that_cannot_be_read_again_keeps_its_answer(models):
    # The check reads the path at times of its own, where this one has no
    # value: the call answers as it did.
    model = models["WeibullPH"]
    read = []

    def func(t):
        read.append(t)
        return np.where(np.size(t) > 2000, np.nan, 0.2) * np.ones(np.size(t))

    out, said = called(model.sf_tvc, 80.0, CovariatePath.from_callable(func))
    assert max(np.size(t) for t in read) > 2000 and not said
    assert out == pytest.approx(model.sf(80.0, [0.2]), rel=1e-9)
