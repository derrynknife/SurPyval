"""``Parametric.coverage_check``: the coverage of a bound measured by
simulating from the fitted model (the maintainer's decision of 18
December 2026).

The known answer: an Exponential's exact interval on complete data has
coverage exactly ``1 - alpha_ci`` at every sample size, so the check's
estimate must be within three Monte Carlo standard errors of it. The
seeds and replicate counts were fixed before the first run.
"""

import math
import types
import warnings
from unittest import mock

import numpy as np
import pytest

import surpyval as surv
from surpyval.tests.calibration._montecarlo import check_coverage
from surpyval.univariate.parametric import _coverage_check
from surpyval.utils._coverage import rate_se
from surpyval.utils.no_maximum import AT_A_MAXIMUM, fit_anyway
from surpyval.utils.rng import as_generator

#: Fixed before the first run (18 December 2026).
SEED = 20261218

#: Ten units whose Exponential fit has rate 0.5 exactly, the
#: ``Exponential[complete]`` study of ``test_coverage_exact.py``.
TEN = [1.0] * 5 + [3.0] * 5


@pytest.fixture(scope="module")
def exponential():
    model = surv.Exponential.fit(TEN)
    assert model.params[0] == 0.5
    return model


def _quiet(call, *args, **kwargs):
    """Every warning is an error, but the check's notice of a long run is
    off: it is the one warning read from the clock, so with it on, the
    result would depend on the machine's speed (#1943)."""
    with (
        warnings.catch_warnings(),
        mock.patch.object(_coverage_check, "LONG_RUN", math.inf),
    ):
        warnings.simplefilter("error")
        return call(*args, **kwargs)


# -- the known answer ---------------------------------------------------------


def test_exact_interval_has_its_nominal_coverage(exponential):
    n_sim = 2000
    check = _quiet(
        exponential.coverage_check,
        "failure_rate",
        on="param",
        method="exact",
        n_sim=n_sim,
        random_state=SEED,
    )
    se = rate_se(0.95, n_sim)
    print(f"exact param_cb coverage {check.coverage[0]:.4f} (se {se:.4f})")
    assert check.design == "complete" and check.n == 10
    assert check.nominal == 0.95 and check.n_sim == n_sim
    assert check.failed == 0 and check.nan_bounds.tolist() == [0]
    assert abs(check.coverage[0] - 0.95) <= 3 * se
    assert check.truth.tolist() == [0.5]
    total = check.covered + check.below + check.above + check.nan_bounds
    assert total.tolist() == [n_sim]
    # the exact cb on sf is the rate's interval mapped through sf, so
    # the same replicates cover
    sf = _quiet(
        exponential.coverage_check,
        [2.0],
        on="sf",
        method="exact",
        n_sim=n_sim,
        random_state=SEED,
    )
    assert sf.covered.tolist() == check.covered.tolist()


def test_it_measures_the_level_asked_not_the_usual_one(exponential):
    """A 50% exact interval covers half the time: the check measures the
    bound it is given, far from 0.95."""
    n_sim = 1000
    check = _quiet(
        exponential.coverage_check,
        "failure_rate",
        on="param",
        method="exact",
        alpha_ci=0.5,
        n_sim=n_sim,
        random_state=SEED + 1,
    )
    print(f"50% exact coverage {check.coverage[0]:.4f}")
    assert check.nominal == 0.5
    assert abs(check.coverage[0] - 0.5) <= 3 * rate_se(0.5, n_sim)
    # and the misses fall on both sides
    assert check.below[0] > 100 and check.above[0] > 100
    # the standard error is at the coverage observed, not the nominal
    c = check.coverage[0]
    assert c != 0.5
    assert check.standard_error[0] == np.sqrt(c * (1 - c) / n_sim)


def test_agrees_with_the_studies_engine_on_the_exact_study(exponential):
    """The ``Exponential[complete]`` cell of ``test_coverage_exact.py``
    (rate 0.5, n = 10, the exact 95% interval on the rate) by hand, with
    the check's own seeds, counted by the studies' ``check_coverage``:
    the same count as the check's."""
    n_sim = 500
    check = exponential.coverage_check(
        "failure_rate",
        on="param",
        method="exact",
        n_sim=n_sim,
        random_state=SEED + 2,
    )
    root = np.random.SeedSequence(
        as_generator(SEED + 2).integers(2**63 - 1, size=4)
    )
    lower, upper = [], []
    for seed in root.spawn(n_sim):
        g = np.random.default_rng(seed)
        refit = surv.Exponential.fit(exponential.random(10, random_state=g))
        lo, hi = refit.param_cb("failure_rate", method="exact")
        lower.append(lo)
        upper.append(hi)
    cov = check_coverage(
        np.array(lower)[:, None],
        np.array(upper)[:, None],
        0.5,
        0.95,
        "by hand",
        pooled=False,
    )
    assert (cov * n_sim).round().astype(int).tolist() == check.covered.tolist()


# -- the designs --------------------------------------------------------------


def _detected(model, **kwargs):
    return _coverage_check._design(model, kwargs.get("design"))


def test_complete_data_with_counts_keep_the_total():
    model = surv.Weibull.fit([2.0, 3.0, 5.0, 8.0], n=[3, 1, 2, 4])
    design = _detected(model)
    assert design.name == "complete" and design.n == 10
    x, c, n = _coverage_check._simulate(
        model, design, np.random.default_rng(0)
    )
    assert x.size == 10 and not c.any() and n.sum() == 10


def test_type_one_censoring_is_read_and_reproduced():
    model = surv.Weibull.fit(
        [4, 7, 9, 12, 15, 21, 25], c=[0, 0, 0, 0, 0, 0, 1], n=[1] * 6 + [4]
    )
    design = _detected(model)
    assert (design.name, design.censor_time, design.n) == ("type1", 25.0, 10)
    for seed in range(5):
        x, c, n = _coverage_check._simulate(
            model, design, np.random.default_rng(seed)
        )
        assert (x <= 25.0).all() and (x[c == 1] == 25.0).all()
        assert n.sum() == 10


def test_type_two_censoring_is_read_and_reproduced():
    # 10 units stopped at the 6th failure: the 4 survivors at 15
    model = surv.Weibull.fit(
        [4, 7, 9, 12, 13, 15, 15], c=[0] * 6 + [1], n=[1] * 6 + [4]
    )
    # ambiguous with a type I test stopped at 15 with a failure on it:
    # read as type II, with a warning saying so and how to say type I
    with pytest.warns(
        UserWarning, match=r"all 4 censored units are at 15.*" r"design=15"
    ):
        design = _detected(model)
    assert (design.name, design.failures, design.n) == ("type2", 6, 10)
    x, c, n = _coverage_check._simulate(
        model, design, np.random.default_rng(1)
    )
    assert n[c == 0].sum() == 6 and n[c == 1].tolist() == [4]
    assert x[c == 1][0] == x[c == 0].max()
    with pytest.warns(UserWarning, match="ambiguous"):
        check = model.coverage_check([10.0], n_sim=20, random_state=1)
    assert check.design == "type2" and check.failures == 6
    # saying so is not warned of; the time itself is type I
    explicit = _quiet(_detected, model, design="type2")
    assert explicit.failures == 6
    assert _quiet(_detected, model, design=15.0).name == "type1"


def test_random_censoring_draws_from_the_reverse_kaplan_meier():
    x = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    c = [0, 1, 0, 0, 1, 0, 1, 0, 0, 0]  # the largest observation a failure
    model = surv.Weibull.fit(x, c=c)
    design = _detected(model)
    assert design.name == "random" and design.tau == 11.0
    draws = []
    for seed in range(200):
        xs, cs, _ = _coverage_check._simulate(
            model, design, np.random.default_rng(seed)
        )
        draws.extend(xs[cs == 1])
    # every censoring time is an observed censoring time, or the end of
    # follow-up, where the estimate's leftover probability is put
    assert set(np.unique(draws)) <= {3.0, 6.0, 8.0, 11.0}
    assert 11.0 in set(draws)
    check = model.coverage_check([5.0], n_sim=10, random_state=3)
    assert check.design == "random"


def test_design_can_be_overridden():
    model = surv.Weibull.fit(
        [4, 7, 9, 12, 15, 21, 25], c=[0, 0, 0, 0, 0, 0, 1], n=[1] * 6 + [4]
    )
    assert _detected(model, design="random").name == "random"
    assert _detected(model, design="complete").name == "complete"
    assert _detected(model, design="type2").failures == 6
    given = _detected(model, design=30.0)
    assert (given.name, given.censor_time) == ("type1", 30.0)
    times = np.linspace(10.0, 40.0, 10)
    fixed = _detected(model, design=times)
    assert fixed.name == "fixed"
    xs, cs, _ = _coverage_check._simulate(
        model, fixed, np.random.default_rng(0)
    )
    assert (xs <= times).all() and (xs[cs == 1] == times[cs == 1]).all()
    check = model.coverage_check(
        [10.0], n_sim=10, design="random", random_state=0
    )
    assert check.design == "random"


@pytest.mark.parametrize(
    "design, words",
    [
        ("type3", "'design' must be one of"),
        ([1.0, 2.0], "one censoring time per unit, 10"),
        (-1.0, "above the start of the model's support"),
        (0.0, "above the start of the model's support"),
        (-np.ones(10), "above the start of the model's support"),
        ("abc", "'design' must be one of"),
        ([np.nan] * 10, "design must be one of"),
    ],
)
def test_a_design_it_cannot_take_is_refused(design, words):
    model = surv.Weibull.fit(
        [4, 7, 9, 12, 15, 21, 25], c=[0, 0, 0, 0, 0, 0, 1], n=[1] * 6 + [4]
    )
    with pytest.raises(ValueError, match=words):
        model.coverage_check([10.0], n_sim=5, design=design)


def test_type_one_override_needs_censored_units():
    model = surv.Weibull.fit([4, 7, 9, 12, 15, 21])
    with pytest.raises(ValueError, match="design=T"):
        model.coverage_check([10.0], n_sim=5, design="type1")


# -- seeds, sides, points -----------------------------------------------------


def test_reproducible_under_random_state(exponential):
    def run(rs):
        return exponential.coverage_check(
            [1.0, 2.0], n_sim=30, random_state=rs
        )

    a, b = run(5), run(5)
    assert a.covered.tolist() == b.covered.tolist()
    assert a.below.tolist() == b.below.tolist()
    np.random.seed(11)
    c = run(None)
    np.random.seed(11)
    d = run(None)
    assert c.covered.tolist() == d.covered.tolist()
    assert c.above.tolist() == d.above.tolist()


@pytest.mark.parametrize("bound", ["lower", "upper"])
def test_one_sided_bounds_miss_on_one_side_only(exponential, bound):
    check = exponential.coverage_check(
        "failure_rate",
        on="param",
        method="exact",
        bound=bound,
        n_sim=400,
        random_state=SEED + 3,
    )
    if bound == "lower":
        assert check.below.tolist() == [0]
    else:
        assert check.above.tolist() == [0]
    assert abs(check.coverage[0] - 0.95) <= 3 * rate_se(0.95, 400)


def test_vector_x_gives_pointwise_coverage(exponential):
    check = exponential.coverage_check(
        [0.5, 2.0, 6.0], n_sim=50, random_state=2
    )
    assert check.coverage.shape == (3,) and check.truth.shape == (3,)
    assert np.allclose(check.truth, exponential.sf([0.5, 2.0, 6.0]))
    q = exponential.coverage_check(
        [0.1, 0.5], on="quantile", n_sim=50, random_state=2
    )
    assert np.allclose(q.truth, exponential.qf([0.1, 0.5]))
    mean = exponential.coverage_check(on="mean", n_sim=50, random_state=2)
    assert mean.truth.tolist() == [2.0]
    assert "Coverage Check" in repr(check) and "MC se" in repr(check)


#: 30 draws of an offset Weibull (gamma 10, alpha 20, beta 3), rounded:
#: a fit with a verified maximum.
OFFSET_DATA = np.round(10 + surv.Weibull.random(30, 20, 3, random_state=1), 2)


def test_falls_out_for_an_offset_and_an_mpp_fit():
    offset = surv.Weibull.fit(OFFSET_DATA, offset=True)
    assert offset.maximum == "local maximum"
    with pytest.warns(UserWarning) as caught:
        check = offset.coverage_check([25.0], n_sim=10, random_state=4)
    # the model's own Wald bound says it holds the offset at its
    # estimate, and the end of the check counts the replicates that did
    assert any("10 of 10 replicates" in str(w.message) for w in caught)
    assert check.n_sim == 10 and check.failed == 0 and check.warned == 10
    mpp = surv.Weibull.fit(OFFSET_DATA, how="MPP")
    with pytest.raises(ValueError, match="Only MLE has confidence bounds"):
        mpp.coverage_check([25.0], n_sim=10)
    with pytest.warns(UserWarning, match="bootstrap bound's own fits"):
        check = mpp.coverage_check(
            [25.0], method="bootstrap", n_boot=5, n_sim=3, random_state=4
        )
    assert check.failed == 0 and check.fits == 18


# -- failures are counted, never dropped --------------------------------------


def test_failed_refits_are_counted_as_misses(exponential, monkeypatch):
    refit = _coverage_check._refit
    calls = {"k": 0}

    def flaky(model, x, c, n):
        calls["k"] += 1
        if calls["k"] % 4 == 0:
            raise RuntimeError("forced")
        return refit(model, x, c, n)

    monkeypatch.setattr(_coverage_check, "_refit", flaky)
    with pytest.warns(UserWarning, match="10 of 40 replicates' refit raised"):
        check = exponential.coverage_check(
            "failure_rate", on="param", n_sim=40, random_state=1
        )
    with pytest.warns(UserWarning, match="few failures"):
        exponential.coverage_check(
            "failure_rate", on="param", n_sim=8, random_state=1
        )
    assert check.failed == 10
    assert check.covered[0] <= 30
    total = check.covered + check.below + check.above + check.nan_bounds
    assert check.bound_failed == 0
    assert (total + check.failed).tolist() == [40]
    assert check.coverage[0] == check.covered[0] / 40


def test_nan_bounds_are_counted_as_misses(exponential, monkeypatch):
    cb = surv.Parametric.cb

    def half_nan(self, x, *args, **kwargs):
        out = cb(self, x, *args, **kwargs)
        if self is not exponential and self.params[0] > 0.5:
            out = np.full(np.shape(out), np.nan)
        return out

    monkeypatch.setattr(surv.Parametric, "cb", half_nan)
    with pytest.warns(UserWarning, match="gave a nan bound"):
        check = exponential.coverage_check([1.0], n_sim=40, random_state=1)
    assert 0 < check.nan_bounds[0] < 40 and check.failed == 0
    assert check.covered[0] + check.nan_bounds[0] <= 40


# -- the cost -----------------------------------------------------------------


def test_a_nested_bound_says_its_cost_first(exponential):
    with pytest.warns(UserWarning, match=r"3 replicates, about 18 fits"):
        check = exponential.coverage_check(
            [1.0],
            method="bootstrap",
            n_boot=5,
            n_sim=3,
            random_state=1,
        )
    assert check.fits == 18 and check.seconds > 0


def test_a_long_run_says_its_cost_first(exponential, monkeypatch):
    monkeypatch.setattr(_coverage_check, "LONG_RUN", 0.0)
    with pytest.warns(UserWarning, match="should take about"):
        exponential.coverage_check([1.0], n_sim=3, random_state=1)


def _ticking(monkeypatch, step):
    """The check's clock, moved on ``step`` seconds at each read: a
    replicate then takes ``step`` seconds on any machine."""
    now = [0.0]

    def tick():
        now[0] += step
        return now[0]

    monkeypatch.setattr(
        _coverage_check, "time", types.SimpleNamespace(perf_counter=tick)
    )


def test_a_run_estimated_within_the_limit_is_silent(exponential, monkeypatch):
    _ticking(monkeypatch, 2.0)  # 20 replicates of 2 s: 40 s, within 60 s
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        exponential.coverage_check([1.0], n_sim=20, random_state=1)


def test_a_run_estimated_past_the_limit_says_so(exponential, monkeypatch):
    _ticking(monkeypatch, 4.0)  # 20 replicates of 4 s: 80 s, past 60 s
    with pytest.warns(UserWarning, match="about 80 s"):
        exponential.coverage_check([1.0], n_sim=20, random_state=1)


# -- refusals -----------------------------------------------------------------


@pytest.mark.parametrize(
    "make, words",
    [
        (lambda: surv.Weibull.from_params([10, 2]), "needs the data"),
        (
            lambda: surv.Weibull.fit([1, 2, 3, 4, 5], w=[1, 2, 1, 2, 1]),
            "weighted",
        ),
        (
            lambda: surv.Weibull.fit(
                [1, 2, 3, 4, 5, 6, 9, 9], c=[0] * 6 + [1, 1], lfp=True
            ),
            "limited-failure",
        ),
        (
            lambda: surv.Weibull.fit([0, 0, 1, 2, 3, 4, 5], zi=True),
            "zero-inflated",
        ),
        (lambda: surv.Poisson.fit([1, 2, 2, 3, 5]), "discrete"),
        (
            lambda: surv.Weibull.fit(
                [[1, 2], [2, 4], [3, 5], [4, 8], [1, 3]], c=[2] * 5
            ),
            "interval-censored",
        ),
        (
            lambda: surv.Weibull.fit([2, 3, 4, 5, 6, 7], tl=1.0),
            "truncated",
        ),
    ],
)
def test_a_design_it_cannot_reproduce_is_refused(make, words):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = make()
    reason = _coverage_check.refusal(model)
    assert reason is not None and words in reason
    with pytest.raises(ValueError, match=words) as raised:
        model.coverage_check([1.0], n_sim=5)
    # every refusal says what to do instead
    message = str(raised.value)
    assert any(
        w in message
        for w in ("bootstrap", "model.random", "random_data", "to_dict")
    ), message


@pytest.mark.parametrize(
    "kwargs, words",
    [
        ({"x": [1.0], "on": "pdf"}, "'on' must be one of"),
        ({"x": None}, "give the points"),
        ({"x": "beta"}, "must be numbers"),
        ({"x": [np.inf]}, "finite"),
        ({"x": [1.5], "on": "quantile"}, "strictly between 0 and 1"),
        ({"x": 3.0, "on": "param"}, "name the parameter"),
        ({"x": "shape", "on": "param"}, "Unknown parameter"),
        ({"x": 1.0, "on": "mean"}, "takes no x"),
        ({"x": [1.0], "n_sim": 1}, "n_sim must be a whole number"),
        ({"x": [1.0], "n_sim": 2.5}, "n_sim must be a whole number"),
        ({"x": [1.0], "n_boot": 0}, "n_boot must be a whole number"),
        ({"x": [1.0], "bound": "both"}, "'bound' must be one of"),
        ({"x": [1.0], "alpha_ci": 1.5}, "alpha_ci"),
        ({"x": [1.0], "method": "jackknife"}, "method"),
        ({"x": [1.0], "method": 3}, "method must be the name"),
        ({"x": [1.0], "bound_options": {"alpha_ci": 0.1}}, "own argument"),
        ({"x": [1.0], "bound_options": [1]}, "must be a dict"),
    ],
)
def test_an_argument_it_does_not_take_is_refused(exponential, kwargs, words):
    kwargs = {"n_sim": 5, **kwargs}
    with pytest.raises(ValueError, match=words):
        exponential.coverage_check(**kwargs)


def test_refusal_is_none_for_a_plain_fit(exponential):
    assert _coverage_check.refusal(exponential) is None


# -- review of 18 December 2026 -----------------------------------------------

#: Fixed before the first run of the tests below (18 December 2026).
SEED_REVIEW = 20261219


def test_random_censoring_probabilities_match_the_hand_reverse_km():
    """The reverse Kaplan-Meier of the data below, by hand: the censored
    units at 3, 6 and 8 are its events (at risk 9, 6 and 4 after the
    failures before them), so it puts 1/9 at 3, 4/27 at 6, 5/27 at 8,
    and leaves 5/9, which goes to the largest observation, 11. Each unit
    draws its own time: 1000 replicates of 10 units, each frequency
    within 4 standard errors of its probability (fixed beforehand)."""
    x = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11]
    c = [0, 1, 0, 0, 1, 0, 1, 0, 0, 0]
    model = surv.Weibull.fit(x, c=c)
    design = _detected(model)
    rng = np.random.default_rng(SEED_REVIEW)
    draws = np.array(
        [_coverage_check.censoring_times(design, rng) for _ in range(1000)]
    )
    assert draws.shape == (1000, 10)
    expected = {3.0: 1 / 9, 6.0: 4 / 27, 8.0: 5 / 27, 11.0: 5 / 9}
    assert set(np.unique(draws)) == set(expected)
    for time_, p in expected.items():
        freq = float(np.mean(draws == time_))
        print(f"P({time_}) {freq:.4f} against {p:.4f}")
        assert abs(freq - p) <= 4 * rate_se(p, draws.size)
    # one time per unit, not one per data set: all ten equal has
    # probability sum(p ** 10) < 0.003
    all_equal = float(np.mean((draws == draws[:, :1]).all(axis=1)))
    assert all_equal < 0.05


def test_random_censoring_respects_the_counts():
    """With counts: 3 failures at 2, 2 censored at 3, 1 failure at 5 and
    4 censored at 8 are 10 units, and the reverse Kaplan-Meier puts 2/7
    at 3 (2 of 7 at risk) and 5/7 at 8 (1/3 and 2/3 if the counts were
    ignored). 1000 replicates, 4 standard errors."""
    model = surv.Weibull.fit([2, 3, 5, 8], c=[0, 1, 0, 1], n=[3, 2, 1, 4])
    design = _detected(model)
    assert design.name == "random" and design.n == 10
    rng = np.random.default_rng(SEED_REVIEW + 1)
    draws = np.array(
        [_coverage_check.censoring_times(design, rng) for _ in range(1000)]
    )
    assert draws.shape == (1000, 10)
    for time_, p in {3.0: 2 / 7, 8.0: 5 / 7}.items():
        freq = float(np.mean(draws == time_))
        print(f"P({time_}) {freq:.4f} against {p:.4f}")
        assert abs(freq - p) <= 4 * rate_se(p, draws.size)


def test_unverified_refits_are_counted():
    """An ExpoWeibull fit to ten points: some refits do not reach a
    verified maximum; the check counts them, as a loop over its own
    replicates finds them. One that a limit of the family fits better
    than has reached a maximum, and is not among them. (Refits proven to have
    no maximum are refused, and counted apart: here each is made all the
    same.)"""
    with fit_anyway():
        _count_the_unverified()


def _count_the_unverified():
    x = [2.1, 3.4, 4.0, 5.5, 6.2, 7.9, 8.8, 9.6, 11.0, 13.5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.ExpoWeibull.fit(x)
    with pytest.warns(UserWarning, match="did not reach a verified maximum"):
        check = model.coverage_check([5.0], n_sim=20, random_state=1)
    design = _detected(model)
    root = np.random.SeedSequence(as_generator(1).integers(2**63 - 1, size=4))
    unverified = 0
    for seed in root.spawn(20):
        g = np.random.default_rng(seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            xs, cs, ns = _coverage_check._simulate(model, design, g)
            refit = _coverage_check._refit(model, xs, cs, ns)
        unverified += refit.maximum not in AT_A_MAXIMUM
    print(f"unverified {check.unverified} of 20")
    assert check.unverified == unverified > 0


def test_refits_keep_fixed_parameters():
    x = [26, 48, 130, 93, 28, 73, 79, 38, 117, 31, 68, 84, 73, 93, 118]
    model = surv.Weibull.fit(x, fixed={"beta": 2.0})
    design = _detected(model)
    for seed in range(3):
        xs, cs, ns = _coverage_check._simulate(
            model, design, np.random.default_rng(seed)
        )
        refit = _coverage_check._refit(model, xs, cs, ns)
        assert refit.params[1] == 2.0 and refit._user_fixed_idx() == {1}
    # a fixed parameter has no bound to check
    with pytest.raises(ValueError, match="'beta' is fixed"):
        model.coverage_check("beta", on="param", n_sim=5)


# -- the bound's refusal is the check's; failures are misses ------------------

#: The reviewer's data: type II-looking (every censored unit at the last
#: failure), simulated as type I at 3, where the exact bound does not
#: exist.
S1_DATA = dict(
    x=[0.4, 1.0, 1.7, 2.5, 3.0, 3.0], c=[0, 0, 0, 0, 0, 1], n=[1] * 5 + [7]
)


def test_a_bound_with_no_data_of_the_design_refuses_by_failing_everywhere():
    """The review's example: data read as type II, simulated as type I at
    3, where the exact bound refuses every data set. Every replicate's
    bound fails, so the check refuses; the type II design it reads has
    the bound."""
    model = surv.Exponential.fit(**S1_DATA)
    with pytest.raises(ValueError, match="no replicate of the 50") as e:
        model.coverage_check(
            "failure_rate",
            on="param",
            method="exact",
            n_sim=50,
            random_state=701,
            design=3.0,
        )
    message = str(e.value)
    assert "50 bounds raised" in message and "no exact bound" in message
    with pytest.warns(UserWarning, match="ambiguous"):
        check = model.coverage_check(
            "failure_rate",
            on="param",
            method="exact",
            n_sim=50,
            random_state=701,
        )
    assert check.design == "type2" and check.failed == 0
    assert check.bound_failed == 0


def test_a_bound_the_users_fit_does_not_have_refuses_before_simulating():
    """An exact bound on type I data: refused by the call on the user's
    own fit, with the bound's own message, before anything is
    simulated."""
    model = surv.Exponential.fit(
        [0.4, 1.0, 1.7, 2.5, 3.0], c=[0, 0, 0, 0, 1], n=[1, 1, 1, 1, 6]
    )
    with pytest.raises(ValueError, match="no exact bound") as e:
        model.coverage_check(
            "failure_rate", on="param", method="exact", n_sim=5
        )
    assert "coverage_check" not in str(e.value)


#: The second review's examples (18 Dec 2026): offset Weibull fits whose
#: bound exists for the user's data and raises a plain ValueError on some
#: simulated data sets of the same design.
OFFSET_WALD = 20 + surv.Weibull.random(
    20, 30.0, 3.0, random_state=np.random.default_rng(1)
)
OFFSET_LR = 20 + surv.Weibull.random(
    15, 30.0, 1.5, random_state=np.random.default_rng(4)
)


@fit_anyway()
def test_an_offset_wald_check_reports_its_bound_failures():
    """The Wald bound on the offset needs a shape above 2: it exists for
    the fit, and refuses the refits whose shape is below 2. Those are
    misses, counted apart from refit failures, not a refusal."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(OFFSET_WALD, offset=True)
        assert model.param_cb("gamma").shape == (2,)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check = model.coverage_check(
            "gamma", on="param", n_sim=40, random_state=1
        )
    said = [str(w.message) for w in caught]
    # the bound's own warning on the user's fit passes through; the end
    # of the check counts the replicates whose bound raised
    assert any("Wald upper bound on gamma" in m for m in said)
    assert any("replicates' bound raised" in m for m in said)
    # only bounds failed: no advice about refit failures and the design
    end = next(m for m in said if "replicates' bound raised" in m)
    assert "few failures" not in end and "another method" in end
    assert 0 < check.bound_failed < 40 and check.failed == 0
    total = check.covered + check.below + check.above + check.nan_bounds
    assert (total + check.bound_failed).tolist() == [40]
    assert check.coverage[0] == check.covered[0] / 40


@fit_anyway()
def test_an_offset_likelihood_ratio_check_reports_its_bound_failures():
    """The likelihood-ratio bound of an offset fit whose refit has a
    shape below 1 (an unbounded likelihood): a miss, not a refusal."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Weibull.fit(OFFSET_LR, offset=True)
        assert model.param_cb("beta", method="lr").shape == (2,)
    with pytest.warns(UserWarning, match="The bounds raised: ValueError"):
        check = model.coverage_check(
            "beta", on="param", method="lr", n_sim=20, random_state=9
        )
    assert 0 < check.bound_failed < 20
    assert check.coverage[0] == check.covered[0] / 20


@pytest.mark.parametrize(
    "error",
    [
        RuntimeError("numerical"),
        np.linalg.LinAlgError("singular"),
        ValueError("a plain refusal of these data"),
        "no maximum",
    ],
)
def test_a_bound_that_raises_on_a_replicate_is_a_miss(
    exponential, monkeypatch, error
):
    from surpyval.utils.no_maximum import NoFiniteMaximumError

    cb = surv.Parametric.cb
    calls = {"k": 0}

    def flaky(self, x, *args, **kwargs):
        if self is not exponential:
            calls["k"] += 1
            if calls["k"] % 5 == 0:
                if error == "no maximum":
                    raise NoFiniteMaximumError("no maximum")
                raise error
        return cb(self, x, *args, **kwargs)

    monkeypatch.setattr(surv.Parametric, "cb", flaky)
    with pytest.warns(UserWarning, match="8 of 40 replicates' bound raised"):
        check = exponential.coverage_check([1.0], n_sim=40, random_state=1)
    assert check.bound_failed == 8 and check.failed == 0


def test_every_replicate_failing_refuses(exponential, monkeypatch):
    refit = _coverage_check._refit
    calls = {"k": 0}

    def all_but_one(model, x, c, n):
        calls["k"] += 1
        if calls["k"] > 1:
            raise RuntimeError("forced")
        return refit(model, x, c, n)

    monkeypatch.setattr(_coverage_check, "_refit", all_but_one)
    # one replicate survives: a coverage of at most 1 in 10, reported
    with pytest.warns(UserWarning, match="9 of 10 replicates' refit raised"):
        check = exponential.coverage_check([1.0], n_sim=10, random_state=1)
    assert check.failed == 9 and check.covered[0] == 1
    assert check.coverage[0] == 0.1

    def broken(model, x, c, n):
        raise RuntimeError("forced")

    monkeypatch.setattr(_coverage_check, "_refit", broken)
    with pytest.raises(ValueError, match="no replicate of the 10"):
        exponential.coverage_check([1.0], n_sim=10, random_state=1)


def test_design_corner_values():
    model = surv.Weibull.fit([4, 7, 9, 12, 15, 21])
    with pytest.raises(ValueError, match="design must be one of"):
        model.coverage_check([10.0], n_sim=5, design=True)
    with pytest.raises(ValueError, match="design must be one of"):
        model.coverage_check([10.0], n_sim=5, design=[True] * 6)
    # censored at infinity: nothing is censored, the complete design
    assert _detected(model, design=np.inf).name == "complete"
    check = model.coverage_check(
        [10.0], n_sim=5, design=np.inf, random_state=1
    )
    assert check.design == "complete" and check.censor_time is None


def test_a_censoring_time_below_zero_is_taken_where_the_support_allows():
    x = [-12.1, -10.5, -9.7, -8.8, -8.1, -7.6, -6.7, -6.0]
    model = surv.Normal.fit(x)
    check = _quiet(
        model.coverage_check, [-9.0], n_sim=20, design=-6.5, random_state=2
    )
    assert (check.design, check.censor_time) == ("type1", -6.5)
    assert check.failed == 0


# -- third review (19 Dec 2026) -----------------------------------------------


@pytest.mark.parametrize(
    "error", [TypeError("bug"), AttributeError("bug"), NameError("bug")]
)
def test_a_programming_error_on_a_replicate_propagates(
    exponential, monkeypatch, error
):
    """An error in code (the package's or the caller's), raised only on
    a refit's bound, is not a miss: it propagates."""
    cb = surv.Parametric.cb
    calls = {"k": 0}

    def buggy(self, x, *args, **kwargs):
        if self is not exponential:
            calls["k"] += 1
            if calls["k"] == 3:
                raise error
        return cb(self, x, *args, **kwargs)

    monkeypatch.setattr(surv.Parametric, "cb", buggy)
    with pytest.raises(type(error), match="bug"):
        exponential.coverage_check([1.0], n_sim=10, random_state=1)


def test_bound_failures_are_counted_by_type(exponential, monkeypatch):
    """A later failure of another type is not hidden behind the first:
    the warning counts each type, with its first message."""
    cb = surv.Parametric.cb
    calls = {"k": 0}

    def mixed(self, x, *args, **kwargs):
        if self is not exponential:
            calls["k"] += 1
            if calls["k"] == 2:
                raise ValueError("first kind")
            if calls["k"] == 4:
                raise ValueError("later of the first type")
            if calls["k"] == 6:
                raise RuntimeError("SECOND KIND")
        return cb(self, x, *args, **kwargs)

    monkeypatch.setattr(surv.Parametric, "cb", mixed)
    # the notice of a long run (read from the clock) is a warning naming
    # coverage_check too: off, so the count is the same on any machine
    monkeypatch.setattr(_coverage_check, "LONG_RUN", math.inf)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        check = exponential.coverage_check([1.0], n_sim=10, random_state=1)
    end = [
        str(w.message) for w in caught if "coverage_check" in str(w.message)
    ]
    assert check.bound_failed == 3
    assert len(end) == 1
    assert "ValueError 2 times" in end[0] and "first kind" in end[0]
    assert "RuntimeError 1 times" in end[0] and "SECOND KIND" in end[0]
    # the first message of each type is kept, not the last
    assert "later of the first type" not in end[0]


def test_no_replicate_producing_a_bound_refuses(exponential, monkeypatch):
    """Half the bounds raise, the other half are nan: no replicate
    produced a bound, so the check refuses, with the split."""
    cb = surv.Parametric.cb
    calls = {"k": 0}

    def nothing(self, x, *args, **kwargs):
        out = cb(self, x, *args, **kwargs)
        if self is not exponential:
            calls["k"] += 1
            if calls["k"] % 2:
                raise ValueError("raised")
            return np.full(np.shape(out), np.nan)
        return out

    monkeypatch.setattr(surv.Parametric, "cb", nothing)
    with pytest.raises(ValueError, match="no replicate of the 10") as e:
        exponential.coverage_check([1.0], n_sim=10, random_state=1)
    assert "5 bounds raised, and 5 bounds were nan" in str(e.value)


def test_a_bound_option_the_bound_does_not_take_is_refused(exponential):
    with pytest.raises(
        ValueError, match="bound_options: foo is not a keyword"
    ):
        exponential.coverage_check([1.0], n_sim=5, bound_options={"foo": 1})
    with pytest.raises(ValueError, match="bound_options: n_sim is not") as e:
        exponential.coverage_check(
            on="mean", n_sim=5, bound_options={"n_sim": 9}
        )
    # mean_cb takes nothing further, and says so
    assert "it takes no further keywords" in str(e.value)


@pytest.mark.parametrize(
    "on, x, key",
    [
        ("sf", [1.0], "x"),
        ("sf", [1.0], "on"),
        ("param", "failure_rate", "name"),
        ("quantile", [0.1], "p"),
    ],
)
def test_the_target_in_bound_options_is_refused(exponential, on, x, key):
    """What the check bounds is its own x and on, not a bound option."""
    with pytest.raises(ValueError, match=f"bound_options: {key} is what"):
        exponential.coverage_check(x, on=on, n_sim=5, bound_options={key: 1.0})
    # and a bad key's message does not offer the target as a keyword
    with pytest.raises(ValueError, match="bound_options: foo") as e:
        exponential.coverage_check(x, on=on, n_sim=5, bound_options={"foo": 1})
    offered = str(e.value).split("; ", 1)[1].split(" (beside")[0]
    for name in ("x", "on", "name", "p"):
        assert name not in offered.replace("it takes ", "").split(", ")


@pytest.mark.parametrize("where", ["_simulate", "_refit"])
def test_a_programming_error_in_the_simulation_or_refit_propagates(
    exponential, monkeypatch, where
):
    original = getattr(_coverage_check, where)
    calls = {"k": 0}

    def buggy(*args, **kwargs):
        calls["k"] += 1
        if calls["k"] == 3:
            raise TypeError("bug in " + where)
        return original(*args, **kwargs)

    monkeypatch.setattr(_coverage_check, where, buggy)
    with pytest.raises(TypeError, match="bug in " + where):
        exponential.coverage_check([1.0], n_sim=10, random_state=1)


def test_a_point_with_a_bound_is_a_bound_produced(exponential, monkeypatch):
    """At two points, one always nan: every replicate produced a bound at
    the other, so the check reports (it refuses only when every point of
    every replicate is nan or raised)."""
    cb = surv.Parametric.cb

    def half(self, x, *args, **kwargs):
        out = np.array(cb(self, x, *args, **kwargs), dtype=float)
        if self is not exponential:
            out[1] = np.nan
        return out

    monkeypatch.setattr(surv.Parametric, "cb", half)
    with pytest.warns(UserWarning, match="gave a nan bound"):
        check = exponential.coverage_check(
            [1.0, 2.0], n_sim=10, random_state=1
        )
    assert check.nan_bounds.tolist() == [0, 10]
    assert check.coverage[1] == 0.0 and check.coverage[0] > 0


def test_an_all_nan_refusal_says_only_what_happened(exponential, monkeypatch):
    cb = surv.Parametric.cb

    def nan(self, x, *args, **kwargs):
        out = cb(self, x, *args, **kwargs)
        if self is not exponential:
            return np.full(np.shape(out), np.nan)
        return out

    monkeypatch.setattr(surv.Parametric, "cb", nan)
    with pytest.raises(ValueError, match="10 bounds were nan") as e:
        exponential.coverage_check([1.0], n_sim=10, random_state=1)
    message = str(e.value)
    assert "said: ''" not in message and "first to raise" not in message
    assert "too few failures" not in message


def test_infinite_censoring_times_are_the_complete_design():
    model = surv.Weibull.fit([4, 7, 9, 12, 15, 21])
    assert _detected(model, design=[np.inf] * 6).name == "complete"
    assert _detected(model, design=np.inf).name == "complete"


def test_a_nested_check_leaves_the_global_random_state_alone(exponential):
    """With an int seed nothing draws from numpy's global stream: not the
    replicates, nor the bound's call on the user's fit (seeded too)."""
    np.random.seed(5)
    expected = np.random.random_sample(3)
    np.random.seed(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        exponential.coverage_check(
            [1.0], method="bootstrap", n_boot=5, n_sim=3, random_state=1
        )
    assert np.random.random_sample(3).tolist() == expected.tolist()


@pytest.mark.parametrize(
    "on, x, key",
    [("sf", [1.0], "p"), ("sf", [1.0], "name"), ("mean", None, "x")],
)
def test_a_target_key_the_bound_does_not_bind_is_an_unknown_key(
    exponential, on, x, key
):
    """Only the arguments the chosen bound binds are the check's own: a
    key no argument of that bound has is refused as any unknown key."""
    with pytest.raises(ValueError, match=f"bound_options: {key} is not a"):
        exponential.coverage_check(x, on=on, n_sim=5, bound_options={key: 1.0})
