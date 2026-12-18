"""``Parametric.coverage_check``: the coverage of a bound measured by
simulating from the fitted model (the maintainer's decision of 18
December 2026).

The known answer: an Exponential's exact interval on complete data has
coverage exactly ``1 - alpha_ci`` at every sample size, so the check's
estimate must be within three Monte Carlo standard errors of it. The
seeds and replicate counts were fixed before the first run.
"""

import warnings

import numpy as np
import pytest

import surpyval as surv
from surpyval.tests.calibration._montecarlo import check_coverage
from surpyval.univariate.parametric import _coverage_check
from surpyval.utils._coverage import rate_se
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
    with warnings.catch_warnings():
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
    design = _detected(model)
    assert (design.name, design.failures, design.n) == ("type2", 6, 10)
    x, c, n = _coverage_check._simulate(
        model, design, np.random.default_rng(1)
    )
    assert n[c == 0].sum() == 6 and n[c == 1].tolist() == [4]
    assert x[c == 1][0] == x[c == 0].max()
    check = model.coverage_check([10.0], n_sim=20, random_state=1)
    assert check.design == "type2" and check.failures == 6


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
        (-1.0, "above 0"),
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
    assert offset.maximum == "verified"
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
    with pytest.warns(UserWarning, match="10 of 40 replicates' refit"):
        check = exponential.coverage_check(
            "failure_rate", on="param", n_sim=40, random_state=1
        )
    assert check.failed == 10
    assert check.covered[0] <= 30
    total = check.covered + check.below + check.above + check.nan_bounds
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
