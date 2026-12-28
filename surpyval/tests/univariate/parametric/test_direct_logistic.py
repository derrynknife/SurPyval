"""The Logistic and the LogLogistic without a search
(``fitters.direct_logistic``, docs/proofs/logistic_solved)."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._existence import theorem_of_fit
from surpyval.univariate.parametric.fitters import direct_logistic as direct
from surpyval.univariate.parametric.fitters import direct_shape
from surpyval.univariate.parametric.fitters import mle as mle_module
from surpyval.univariate.parametric.fitters.direct_shape import DIRECT
from surpyval.utils.newton_down import half_of
from surpyval.utils.no_maximum import NoFiniteMaximumError

LAWS = [sp.Logistic, sp.LogLogistic]
#: The shares of failures at known ages, running units, units found failed
#: and ranges
ROWS = {
    "failures": [1, 0, 0, 0],
    "running": [0.6, 0.4, 0, 0],
    "mixed": [0.3, 0.3, 0.2, 0.2],
    "looks": [0, 0.3, 0.3, 0.4],
    "status": [0, 0.5, 0.5, 0],
}
both_laws = pytest.mark.parametrize("law", LAWS, ids=lambda law: law.name)
all_rows = pytest.mark.parametrize("rows", ROWS)


def sample(seed, rows, law=sp.Logistic, units=40):
    rng = np.random.default_rng([seed, 19])
    z = rng.logistic(size=units)
    x = np.exp(1 + 0.3 * z) if law is sp.LogLogistic else 5 + z
    c = rng.choice([0, 1, -1, 2], units, p=ROWS[rows])
    if rows == "status":
        # (each looked at once: it had failed by then, or was running)
        at = rng.permutation(x)
        x, c = at, np.where(x <= at, -1, 1)
    long = np.where(c == 2, rng.choice([1e-3, 0.5, 4.0], units), 0.0)
    ages = np.column_stack([x, x + long]) if np.any(c == 2) else x
    return {"x": ages, "c": c, "n": rng.integers(1, 5, units)}


def searched(monkeypatch, law, data):
    with monkeypatch.context() as patch:
        patch.setattr(mle_module, "_without_a_search", lambda model: None)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return law.fit(**data)


@both_laws
@all_rows
def test_it_is_what_the_search_ends_at(law, rows, monkeypatch):
    for seed in range(4):
        data = sample(seed, rows, law)
        found, before = law.fit(**data), searched(monkeypatch, law, data)
        assert found.optimizer == DIRECT and before.optimizer != DIRECT
        assert found.maximum == before.maximum == "verified"
        assert found.maximum_gap < 1e-11
        assert found.maximum_check().status == "proven"
        size = max(1.0, abs(before.neg_ll()))
        assert found.neg_ll() <= before.neg_ll() + 1e-9 * size
        np.testing.assert_allclose(found.params, before.params, rtol=1e-3)
        np.testing.assert_allclose(
            found.standard_errors(), before.standard_errors(), rtol=2e-3
        )


@both_laws
@all_rows
@pytest.mark.parametrize("unit", [1e-6, 1e6])
def test_the_unit_of_time_says_nothing(law, rows, unit):
    data = sample(5, rows, law)
    one, there = law.fit(**data), law.fit(**{**data, "x": data["x"] * unit})
    assert there.optimizer == DIRECT
    both = [unit, 1.0] if law is sp.LogLogistic else [unit, unit]
    np.testing.assert_allclose(there.params, one.params * both, rtol=1e-9)
    np.testing.assert_allclose(
        there.standard_errors(), one.standard_errors() * both, rtol=1e-7
    )


def lines(seed, rows, k):
    """The units as they are looked at, with ``k`` covariates, and the best
    line."""
    data = sample(seed, rows)
    x, c, n = data["x"], data["c"], data["n"].astype(float)
    y, long = (x[:, 0], x[:, 1] - x[:, 0]) if x.ndim == 2 else (x, None)
    Z = np.random.default_rng(seed).normal(size=(len(c), k)) + 3.0
    kept = {}
    look = direct._look

    def keep(units, at):
        kept["units"] = units
        return look(units, at)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct, "_look", keep)
        found = direct.best_line(y - 5, c, n, long, Z)
    assert found is not None and np.all(np.isfinite(found.covariance))
    return kept["units"], found


@all_rows
@pytest.mark.parametrize("k", [0, 2])
def test_the_slopes(rows, k):
    units, _ = lines(1, rows, k)
    at = np.array([1.3, 0.2, -0.1, 0.3][: 2 + k])
    seen = direct._look(units, at)
    slope, H = direct._slope(units, seen, at), direct._matrix(units, seen, at)
    for i, d in enumerate(np.eye(2 + k) * 1e-5):
        up, down = direct._look(units, at + d), direct._look(units, at - d)
        assert (up.value - down.value) / 2e-5 == pytest.approx(
            slope[i], rel=1e-7, abs=1e-6
        )
        rise = direct._slope(units, up, at + d)
        rise = rise - direct._slope(units, down, at - d)
        np.testing.assert_allclose(rise / 2e-5, H[i], rtol=1e-6, atol=1e-6)


def test_the_information_is_that_of_the_columns_as_given():
    _, found = lines(2, "mixed", 2)
    whole = found.information @ found.covariance
    np.testing.assert_allclose(whole, np.eye(4), atol=1e-8)
    assert np.all(np.abs(found.slope) < 1e-6)


@all_rows
@pytest.mark.parametrize("k", [0, 2])
def test_the_gap_holds(rows, k):
    """Theorem 4 from places that are not the best."""
    tried = 0
    for seed in range(3):
        units, _ = lines(seed, rows, k)
        # (the best place on the scale of the units, by steps from the start)
        top = np.append([1.8], np.zeros(1 + k))
        for _ in range(100):
            seen = direct._look(units, top)
            H = direct._matrix(units, seen, top)
            slope = direct._slope(units, seen, top)
            step = np.linalg.solve(H, slope)
            top = top - step / max(1.0, 2.0 * np.sqrt(slope @ step))
        least = direct._look(units, top).value
        rng = np.random.default_rng(seed)
        out = np.linalg.cholesky(np.linalg.inv(H))
        for e in 10.0 ** np.arange(-5, 0.6, 0.5):
            at = top + e * out @ rng.normal(size=2 + k)
            seen = direct._look(units, at)
            half = half_of(direct._matrix(units, seen, at))
            slope = direct._slope(units, seen, at)
            gap = direct._short_by(units, seen, at, slope, half)
            if gap is not None:
                tried += 1
                assert -1e-11 <= seen.value - least <= gap * 1.000001 + 1e-11
    assert tried >= 9


def test_nothing_is_said_far_from_the_best_or_below_0():
    units, _ = lines(0, "status", 0)
    for at in ([9.0, 5.0], [-1.0, 0.0]):
        at = np.array(at)
        seen = direct._look(units, at)
        half = half_of(direct._matrix(units, seen, at))
        slope = direct._slope(units, seen, at)
        assert direct._short_by(units, seen, at, slope, half) is None


def test_covariates_as_the_regression_has_them():
    rng = np.random.default_rng(8)
    Z = rng.normal(size=(50, 2)) * [1, 30] + [0, 100]
    y = 1 + Z @ [0.5, 0.02] + 0.5 * rng.logistic(size=50)
    c = rng.choice([0, 1, -1, 2], 50)
    long = rng.uniform(0.1, 1.0, 50)
    found = direct.best_line(y, c, np.ones(50), long, Z)
    x = np.column_stack([y, np.where(c == 2, y + long, y)])
    model = sp.LogisticPO.fit(x, Z=Z, c=c)
    assert found.log_likelihood == pytest.approx(-model.neg_ll(), rel=1e-8)
    b, a = found.params[:2]
    np.testing.assert_allclose([-a / b, 1 / b], model.params[:2], rtol=1e-4)
    np.testing.assert_allclose(
        np.abs(found.params[2:]), np.abs(model.params[2:]), rtol=1e-4
    )


@pytest.mark.parametrize(
    "x, c",
    [
        ([5, 5], [0, 0]),  # one age for all
        ([5, 3], [0, 1]),
        ([10, 20], [-1, 1]),  # found failed before any was running
        ([3, 5, 8], [1, -1, 1]),  # a mean age that is too early
        ([5, 6], [1, 1]),
        ([5, 6], [-1, -1]),
    ],
)
def test_no_best_answer(x, c, monkeypatch):
    y, n = np.array(x, dtype=float), np.ones(len(x))
    assert direct.best_line(y, np.array(c), n) is None
    said = []
    for fit in (sp.Logistic.fit, lambda **k: searched(monkeypatch, *k["of"])):
        data = {"x": x, "c": c}
        given = data if not said else {"of": (sp.Logistic, data)}
        with pytest.raises(NoFiniteMaximumError) as error:
            fit(**given)
        said.append(str(error.value))
    assert said[0] == said[1]


def test_units_looked_at_once_from_a_poor_start():
    """The steps may take b below 0 on the way: a few early failures with
    most of the rest running."""
    solved = 0
    for seed in range(200):
        rng = np.random.default_rng([seed, 23])
        y = rng.normal(size=8) * [1, 1, 1, 1, 1, 1, 1, 30]
        c = np.where(rng.logistic(size=8) <= 0.3 * y, -1, 1)
        found = direct.best_line(y, c, np.ones(8))
        early = y[c == -1].min(initial=np.inf) < y[c == 1].max(initial=-np.inf)
        late = (
            early
            and np.any(c == 1)
            and np.any(c == -1)
            and y[c == -1].mean() > y[c == 1].mean()
        )
        assert (found is not None) == late
        solved += late
    assert solved > 50


def test_what_is_searched_for():
    x, c = [2, 3, 4, 5, 7, 8], [0, 0, 1, 0, 1, 0]
    assert sp.LogLogistic.fit(x, c=c).optimizer == DIRECT
    with direct_shape.by_a_search():
        assert sp.LogLogistic.fit(x, c=c).optimizer != DIRECT
    for more in (
        {"tl": 1},
        {"tr": 9},
        {"w": [1, 2, 1, 1, 1, 1]},
        {"fixed": {"beta": 3.0}},
        {"lfp": True},
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.LogLogistic.fit(x, c=c, **more)
        assert model.optimizer != DIRECT
    # (a window that cuts nothing off, and weights that are all the same)
    for more in ({"tl": 0}, {"w": [2] * 6}):
        assert sp.LogLogistic.fit(x, c=c, **more).optimizer == DIRECT


def test_a_law_of_ones_own_is_searched_for():
    class Mine(type(sp.Logistic)):
        def log_sf(self, x, mu, sigma):
            return super().log_sf(x, mu, 1.1 * sigma)

    assert Mine("Mine").fit([2.0, 3, 5, 8, 9]).optimizer != DIRECT


def test_zeros_are_split_off(monkeypatch):
    data = {"x": [0, 0, 3, 4, 5, 7, 9], "c": [0, 0, 0, 0, 0, 0, 1]}
    model = sp.LogLogistic.fit(**data, zi=True)
    before = searched(monkeypatch, sp.LogLogistic, {**data, "zi": True})
    assert model.optimizer == DIRECT and model.f0 == pytest.approx(2 / 7)
    alone = sp.LogLogistic.fit(data["x"][2:], c=data["c"][2:])
    np.testing.assert_allclose(model.params, alone.params, rtol=1e-12)
    assert model.maximum == before.maximum == "verified"
    assert model.neg_ll() <= before.neg_ll() + 1e-9
    late = {**data, "tl": [-np.inf] * 4 + [1] * 3}
    assert sp.LogLogistic.fit(**late, zi=True).optimizer != DIRECT


@both_laws
def test_the_theorem_is_named(law):
    name = "proofs/logistic_solved: Theorem 4"
    assert theorem_of_fit(law.fit([4, 7, 9, 12, 15])) == name
    if law is sp.LogLogistic:
        model = law.fit([0, 4, 7, 9, 12, 15], zi=True)
        name += "; proofs/weibull_direct_late: Theorem 7"
        assert theorem_of_fit(model) == name


@both_laws
def test_ages_out_of_the_ordinary_do_not_hang(law):
    x = np.array([1.0, 2.0, 3.0, 5.0])
    for ages in (x * 1e300, x * 1e-300, 1e9 + 1e-6 * x):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = law.fit(ages)
            except (ValueError, ArithmeticError):
                continue
        assert np.all(np.isfinite(model.params))


def test_narrow_ranges_keep_their_digits():
    """A range 1e-9 wide is a failure at an age, but for its width."""
    y = np.random.default_rng(4).logistic(size=30)
    n, wide = np.ones(30), np.full(30, 1e-9)
    ranges = direct.best_line(y, np.full(30, 2), n, wide)
    exact = direct.best_line(y, np.zeros(30), n)
    np.testing.assert_allclose(ranges.params, exact.params, rtol=1e-8)
    level = ranges.log_likelihood - 30 * np.log(1e-9)
    assert level == pytest.approx(exact.log_likelihood, rel=1e-10)


@pytest.mark.parametrize(
    "change",
    [
        {"y": [np.inf, 1.0, 2.0]},
        {"n": [0.0, 1.0, 1.0]},
        {"c": [2, 0, 0], "long": [0.0, 0.0, 0.0]},
        {"c": [2, 0, 0], "long": [np.inf, 0.0, 0.0]},
        {"y": [1.0, 1.0, 1.0]},
        {"Z": [[1.0], [1.0], [1.0]]},
        {"Z": [[np.nan], [1.0], [1.0]]},
        {"Z": [[0.0, 0.0], [1.0, 2.0], [3.0, 6.0]]},
    ],
)
def test_what_is_no_question(change):
    given = {"y": [0.0, 1.0, 3.0], "c": [0, 0, 0], "n": [1.0, 1.0, 1.0]}
    given = {k: np.array(v) for k, v in {**given, **change}.items()}
    assert direct.best_line(**given) is None
