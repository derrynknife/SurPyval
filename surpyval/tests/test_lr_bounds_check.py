"""The logic of ``scripts/lr_bounds_check.py``, the weekly check of the
likelihood-ratio bounds on random data: its reference against closed
forms, and that a wrong bound is found and counted where it belongs."""

import datetime
import importlib.util
import math
import multiprocessing
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "lr_bounds_check.py"
C95 = float(chi2.ppf(0.95, 1))


@pytest.fixture(scope="module")
def lr():
    spec = importlib.util.spec_from_file_location("lr_bounds_check", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    # (registered first: its dataclasses look their module up by name)
    sys.modules["lr_bounds_check"] = module
    try:
        spec.loader.exec_module(module)
        yield module
    finally:
        sys.modules.pop("lr_bounds_check", None)


@pytest.fixture
def one_level(lr, monkeypatch):
    """95%, two-sided, alone."""
    monkeypatch.setattr(lr, "ALPHAS", (0.05,))
    monkeypatch.setattr(lr, "SIDES", ("two-sided",))


def index_of(lr, model, kind):
    return lr.COMBINATIONS.index((model, kind))


def test_the_reference_is_a_lognormals_closed_form(lr):
    # Complete data: n log(1 + (xbar - mu)^2 / s^2) = c, and
    # n (log(sigma^2 / s^2) + s^2 / sigma^2 - 1) = c.
    case = lr.draw_case(5, index_of(lr, "LogNormal", "complete"))
    y = np.log(case.lo)
    n, mu, s = len(y), y.mean(), y.std()
    reference = lr.Reference(lr.Likelihood(case), {"mu": mu, "sigma": s})
    half = s * math.sqrt(math.expm1(C95 / n))

    def deviance(sigma):
        return n * (2 * math.log(sigma / s) + (s / sigma) ** 2 - 1) - C95

    for side in (-1, 1):
        end = reference.end(("param", "mu"), C95, side)
        assert end.value == pytest.approx(mu + side * half, rel=1e-7)
        end = reference.end(("param", "sigma"), C95, side)
        known = brentq(deviance, *sorted((s, s * 10.0**side)), xtol=1e-14)
        assert end.value == pytest.approx(known, rel=1e-7)


@pytest.mark.parametrize("model", ["Weibull", "Weibull offset", "WeibullPH"])
def test_lamberts_w_and_bisection_give_the_same_slices(lr, model):
    case = lr.draw_case(3, index_of(lr, model, "truncated"))
    like = lr.Likelihood(case)
    assert like.closed
    rng = np.random.default_rng(1)
    g = rng.normal(0.0, 0.3, (20, len(like.names) - 1))
    closed, searched = like.slices(g), lr.SearchedSlices(like, g)
    np.testing.assert_allclose(closed.top, searched.top, rtol=1e-9)
    level = float(np.median(closed.top)) - 1.0
    for a, b in zip(closed.ends(level), searched.ends(level), strict=True):
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_allclose(a, b, rtol=1e-7, atol=1e-7)


def test_an_offset_that_runs_off_leaves_the_region_open(lr):
    # The 95% region of these 33 units runs along a ridge to an offset of
    # minus infinity, as the scale and the shape grow with it.
    case = lr.draw_case(1, index_of(lr, "Weibull offset", "complete"))
    model = lr.fit(case)
    reference = lr.Reference(lr.Likelihood(case), lr.estimates(case, model))
    for target, side in ((("param", "beta"), 1), (("param", "gamma"), -1)):
        end = reference.end(target, C95, side)
        assert end.open
        at = model.beta if target[1] == "beta" else model.gamma
        assert lr.is_right(side * math.inf, end, at, side)
        assert not lr.is_right(at + side, end, at, side)
    assert not reference.end(("param", "beta"), C95, -1).open


def test_the_end_of_a_narrow_tip(lr):
    # The region of these 25 units narrows to a point at the offset's lower
    # end: the profile there, by another minimiser, is the critical value.
    case = lr.draw_case(202653, index_of(lr, "Weibull offset", "truncated"))
    like = lr.Likelihood(case)
    reference = lr.Reference(like, lr.estimates(case, lr.fit(case)))
    c = float(chi2.ppf(0.9, 1))
    for name, side in (("gamma", -1), ("beta", 1)):
        end = reference.end(("param", name), c, side)
        free, other = like.held(
            ("param", name), like.scaled(("param", name), end.q)[0]
        )

        def deviance(u, free=free, other=other, end=end):
            q = end.q + 0.1 * np.array([u[0], u[0], u[1]])
            q[1 - free] = other(q[free])
            return 2 * (reference.best - like(q)[0])

        best = minimize(deviance, [0, 0], method="Nelder-Mead", tol=1e-9)
        assert best.fun == pytest.approx(c, abs=1e-5)


def test_a_truncated_lognormal_that_tends_to_a_power_law(lr):
    # Along mu = -k sigma^2 the density past the entry times tends to a
    # power law's, whose deviance on these 29 units is within 95%: no end.
    case = lr.draw_case(202652, index_of(lr, "LogNormal", "truncated"))
    model = lr.fit(case)
    like = lr.Likelihood(case)
    reference = lr.Reference(like, lr.estimates(case, model))
    failed = case.c == 0
    k = failed.sum() / np.log(case.lo / case.tl).sum()
    power = (np.log(k) - np.log(case.lo[failed])).sum()
    power -= k * np.log(case.lo / case.tl).sum()
    assert 2 * (reference.best - power) < C95
    for name, side in (("sigma", 1), ("mu", -1)):
        assert reference.end(("param", name), C95, side).open
    assert not reference.end(("param", "sigma"), C95, -1).open


def test_an_expoweibull_whose_power_runs_off_leaves_the_region_open(lr):
    # The 95% region of these 46 units runs along a ridge to an infinite
    # mu, sf's upper end growing ever slower: 0.43681 where the scan stops
    # and 0.43802 at mu = exp(110), where the deviance is 3.84146. A climb
    # stopped just before the limit, and called 0.43802 wrong.
    case = lr.draw_case(202652, 83)
    assert (case.model, case.kind) == ("ExpoWeibull", "one time")
    reference = lr.Reference(
        lr.Likelihood(case), lr.estimates(case, lr.fit(case))
    )
    end = reference.end(("sf", case.time), C95, 1)
    # (0.4368086: the best of 2,401 slices along the scan's limit)
    assert end.open and 0.4368086 < end.value < 0.4380
    far = np.array([106.63183556, -3.59580282])
    like = reference.like
    _, high = like.slices(far[None]).ends(reference.best - C95 / 2)
    beyond = like.natural(
        ("sf", case.time),
        like.scaled(("sf", case.time), np.append(far, high))[0],
    )
    assert beyond == pytest.approx(0.43802257, abs=1e-7)
    assert lr.is_right(beyond, end, 0.36, 1)


def test_the_end_of_an_expoweibulls_curved_ridge(lr):
    # The 99% lower end on alpha is far along a ridge at an angle to the
    # scan's grid, where a climb stalled 0.1% short of it. The profile
    # there, by another minimiser, is the critical value.
    case = lr.draw_case(202652, 85)
    assert (case.model, case.kind) == ("ExpoWeibull", "interval")
    like = lr.Likelihood(case)
    reference = lr.Reference(like, lr.estimates(case, lr.fit(case)))
    c = float(chi2.ppf(0.99, 1))
    end = reference.end(("param", "alpha"), c, -1)
    assert not end.open

    def deviance(g):
        q = np.append(g, math.log(end.value))
        return 2 * (reference.best - like(q)[0])

    best = minimize(deviance, end.q[:2], method="BFGS")
    assert best.fun == pytest.approx(c, abs=1e-4)


def planted(lr, target, k, share, warn=None):
    """SurPyval's bounds, with one end moved by ``share`` of itself."""

    def ask(case, model, asked, alpha, side):
        out = lr.surpyval_bound(case, model, asked, alpha, side).copy()
        if asked == target:
            out[k] *= 1 + share
            if warn:
                warnings.warn(warn, RuntimeWarning, stacklevel=1)
        return out

    return ask


@pytest.mark.parametrize(
    "model, kind",
    [("Weibull", "one time"), ("Gamma", "interval"), ("WeibullPH", "random")],
)
@pytest.mark.parametrize("share", [-0.002, 0.002], ids=["short", "past"])
def test_a_planted_wrong_bound_is_found(lr, one_level, model, kind, share):
    case = lr.draw_case(2, index_of(lr, model, kind))
    target = case.targets()[-1]
    result = lr.check(case, planted(lr, target, 1, share))
    assert not result.trouble and not result.skipped
    (finding,) = result.findings
    assert finding.verdict == "silent"
    assert (finding.target, finding.side) == (target, "upper")
    assert finding.off == pytest.approx(share, abs=1e-5)
    assert result.right == result.ends - 1
    assert lr.is_red([result])


def test_a_wrong_bound_that_warned_is_not_red(lr, one_level):
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))
    target = ("param", "beta")
    text = "The likelihood-ratio upper bound on 'beta' is not confirmed"
    for k, verdict in ((1, "warned"), (0, "silent")):
        ask = planted(lr, target, k, 0.01 * (-1) ** k, text)
        result = lr.check(case, ask)
        assert [f.verdict for f in result.findings] == [verdict]
        assert lr.is_red([result]) == (verdict == "silent")


def test_numpys_warning_is_no_word_on_the_bound(lr, one_level):
    # An overflow inside the search counted a wrong bound as warned of.
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))
    asked = planted(lr, ("param", "beta"), 1, -0.01)

    def ask(*call):
        np.exp(np.array([1e4]))
        return asked(*call)

    with pytest.warns(RuntimeWarning, match="overflow encountered"):
        np.exp(np.array([1e4]))
    result = lr.check(case, ask)
    assert [f.verdict for f in result.findings] == ["silent"]
    assert lr.is_red([result])


@pytest.mark.parametrize("kind", ["complete", "interval"])
def test_the_expoweibull_likelihood_is_surpyvals(lr, kind):
    from surpyval import ExpoWeibull

    case = lr.draw_case(11, index_of(lr, "ExpoWeibull", kind))
    like = lr.Likelihood(case)
    model = lr.fit(case)
    q = like.coordinates(lr.estimates(case, model))
    assert like(q)[0] == pytest.approx(-model.neg_ll(), rel=1e-12)
    x = np.array([0.5, 3.0, 30.0])
    for params in ((0.3, 0.7, 0.02), (5.0, 2.0, 40.0), (30.0, 9.0, 0.5)):
        at = dict(zip(like.names, params, strict=True))
        q = like.coordinates(at)
        exact = ExpoWeibull.from_params(params)
        np.testing.assert_allclose(
            like.hazard(q[None], x, 0.0)[0], exact.Hf(x), rtol=1e-9
        )
        for target, value in (
            (("sf", 3.0), exact.sf(3.0)),
            (("quantile", 0.03), exact.qf(0.03)),
            *((("param", name), at[name]) for name in like.names),
        ):
            got = like.natural(target, like.scaled(target, q)[0])
            assert got == pytest.approx(float(value), rel=1e-9)
        # (a power, on no scale through 0: 0.1% of it is what counts)
        assert not like.signed(("param", "mu"))


def test_an_expoweibulls_planted_wrong_bound_is_found(
    lr, one_level, monkeypatch
):
    case = lr.draw_case(6, index_of(lr, "ExpoWeibull", "complete"))
    monkeypatch.setattr(lr.Case, "targets", lambda self: [("param", "mu")])
    result = lr.check(case, planted(lr, ("param", "mu"), 0, -0.002))
    assert not result.trouble and not result.skipped
    (finding,) = result.findings
    assert (finding.verdict, finding.side) == ("silent", "lower")
    assert finding.off == pytest.approx(-0.002, abs=1e-5)
    assert result.right == 1


def test_nan_and_errors(lr, one_level):
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))

    def ask(case, model, target, alpha, side):
        if target[0] == "sf":
            raise ZeroDivisionError("planted")
        if target[0] == "quantile":
            warnings.warn(
                "The likelihood-ratio bound could not be found", stacklevel=1
            )
        return np.full(2, math.nan)

    result = lr.check(case, ask)
    verdicts = [f.verdict for f in result.findings]
    assert verdicts == ["silent"] * 4 + ["no number"] * 2
    assert len(result.trouble) == 1 and "planted" in result.trouble[0]


def test_a_bound_with_an_end_missing_names_its_call(lr, one_level):
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))

    def ask(case, model, target, alpha, side):
        got = lr.surpyval_bound(case, model, target, alpha, side)
        return got[:1] if target == ("param", "beta") else got

    result = lr.check(case, ask)
    (trouble,) = result.trouble
    assert "param_cb('beta'" in trouble and "1 ends for 2" in trouble
    assert lr.is_red([result])


def test_a_data_set_that_gave_no_result_is_red(lr, monkeypatch, capsys):
    # Its process died, or it is in a call that nothing can stop: the pool
    # waits for it until the time limit.
    class Pool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def terminate(self):
            pass

        def imap_unordered(self, run, jobs):
            self.came = [job for job in jobs if job[1] != 1]
            return self

        def next(self, timeout):
            if not self.came:
                raise multiprocessing.TimeoutError
            return lr.Result(*self.came.pop(), "Gamma", "complete")

    monkeypatch.setattr(
        lr.multiprocessing, "get_context", lambda _: SimpleNamespace(Pool=Pool)
    )
    assert lr.main(["--seed", "7", "--sets", "1"]) == 0
    assert "No result" not in capsys.readouterr().out
    assert lr.main(["--seed", "7", "--sets", "3"]) == 1
    assert "No result for data sets 1**" in capsys.readouterr().out


def test_a_call_that_catches_everything_is_stopped(lr, one_level, monkeypatch):
    # As the searches do: an error inside them does not end them.
    monkeypatch.setattr(lr, "CALL_LIMIT", 1)
    case = lr.draw_case(2, index_of(lr, "Weibull", "one time"))

    def ask(case, model, target, alpha, side):
        while target == late:
            try:
                sum(range(1000))
            except Exception:
                pass
        return lr.surpyval_bound(case, model, target, alpha, side)

    late = ("param", "beta")
    result = lr.check(case, ask)
    assert len(result.trouble) == 1
    assert "did not finish" in result.trouble[0]
    assert result.right == result.ends - 2 == 6
    assert lr.is_red([result])
    # After as many as GIVE_UP, the others are left, and it says so.
    monkeypatch.setattr(lr, "GIVE_UP", 1)
    result = lr.check(case, ask)
    assert (len(result.trouble), result.left) == (1, 2)
    assert result.right == result.ends - 2 == 2
    assert "2 more calls on 1 data sets were not made" in lr.summary(
        2, [result], 1
    )


def test_the_known_limits_are_no_wider_than_written(lr):
    offset = lr.draw_case(1, index_of(lr, "Weibull offset", "random"))
    plain = lr.draw_case(1, index_of(lr, "Weibull", "random"))
    truncated = lr.draw_case(1, index_of(lr, "Weibull", "truncated"))

    def known(case, got):
        f = lr.Finding(
            "silent", ("param", "alpha"), 0.05, "upper", "upper", got, 100.0
        )
        return lr.known_limit(case, f, 1)

    assert not known(offset, 99.85)
    assert not known(offset, 97.4)
    assert not known(plain, 99.85)
    assert known(truncated, 60.0)
    assert not known(truncated, 100.15)  # past, not short


def test_a_seed_draws_the_same_data_and_the_printed_code_fits_it(lr):
    import surpyval

    assert lr.seed_of(datetime.date(2026, 12, 22)) == 202652
    assert lr.seed_of(datetime.date(2027, 1, 1)) == 202653
    for index in range(len(lr.COMBINATIONS)):
        case, again = lr.draw_case(9, index), lr.draw_case(9, index)
        np.testing.assert_array_equal(case.lo, again.lo)
        assert 10 <= len(case.c) <= 200
        assert (case.lo >= case.tl).all()
    for model, kind in (("WeibullPH", "truncated"), ("Weibull lfp", "random")):
        case = lr.draw_case(9, index_of(lr, model, kind))
        names = {"surpyval": surpyval}
        exec(lr.data_text(case), names)
        fitted = lr.estimates(case, lr.fit(case))
        assert lr.estimates(case, names["model"]) == fitted


def test_the_summary_counts_and_lists_every_wrong_bound(lr):
    result = lr.Result(7, 3, "Gamma", "complete", ends=48, right=46)
    for verdict in ("silent", "warned"):
        result.findings.append(
            lr.Finding(verdict, ("sf", 2.0), 0.01, "lower", "lower", 0.11, 0.1)
        )
    text = lr.summary(7, [result], 2)
    assert "| **All** | 1 | 48 | 46 | 1 | 1 | 0 | 0 | 0 | 0 |" in text
    assert text.count("sf(2), 99% lower, lower end | 0.11 | 0.1 | +10%") == 2
    assert "Stopped at its time limit, 2 planned" in text
