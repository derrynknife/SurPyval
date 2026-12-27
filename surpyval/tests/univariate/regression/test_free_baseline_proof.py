"""Whether the fits with a baseline left to the data are proven to be the
maximum, and whether the data are proven to have one: ``IntervalCoxPH``,
``CoxPH``'s full likelihood and ``ProportionalOdds``."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

from surpyval import CoxPH, IntervalCoxPH, ProportionalOdds
from surpyval.univariate.regression import _baseline_exists as exists
from surpyval.univariate.regression.proportional_hazards import (
    _concave_baseline as concave,
)
from surpyval.univariate.regression.proportional_hazards import (
    cox_npmle,
    interval_cox,
)
from surpyval.univariate.regression.proportional_odds import (
    proportional_odds as odds,
)
from surpyval.univariate.regression.proportional_odds._proof import (
    _shortfall,
)
from surpyval.utils.maximum_proof import PROVEN_WITHIN
from surpyval.utils.no_maximum import NoFiniteMaximumError

inf = np.inf


def sample(rng, kind, causes=1):
    """Rows ``(x, Z, keywords)`` of a few units: ``late`` in ``kind`` for
    late entry, ``wide`` for intervals."""
    N, p = int(rng.integers(5, 14)), int(rng.integers(1, 3))
    Z = np.round(rng.normal(size=(N, p)), 2)
    if rng.random() < 0.5:
        Z = rng.integers(0, 3, (N, p)).astype(float)
    at = rng.integers(1, 7, N).astype(float)
    wide = rng.integers(0, 4, N) * ("wide" in kind)
    c = np.where(rng.random(N) < 0.3, 1, np.where(wide > 0, 2, 0))
    x = np.column_stack([at, np.where(c == 1, at, at + wide)])
    keywords = {"c": c}
    if "late" in kind:
        early = at - rng.integers(1, 4, N)
        keywords["tl"] = np.where(
            rng.random(N) < 0.5, np.maximum(early, 0), -inf
        )
    if causes > 1:
        names = np.array(list("abc"), dtype=object)[rng.integers(0, causes, N)]
        names[c == 1] = None
        keywords["e"] = names
    return x, Z, keywords


def answer(name, x, Z, c=None, tl=None, tr=None, e=None):
    """Whether there is a maximum, asked of the data as the fit reads them:
    also of data that the fit refuses."""
    Z = np.asarray(Z, dtype=float).reshape(len(x), -1)
    if name == "hazards":
        rows = interval_cox._validate(x, Z, c, None, tl)
        return exists.interval_rows_exist(rows)
    if name == "odds":
        x, c, n, tl, Z = odds._validate(x, Z, c, None, tl)
        return exists.odds_rows_exist(x, Z, c, n, tl)
    return exists.cox_rows_exist(
        *cox_npmle.parse(x, Z, c, None, tl, tr, e, "refuse")
    )


def quiet_fit(fitter, x, Z, keywords):
    """The model, or ``None`` for data that are refused."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return fitter.fit(x, Z, **keywords)
        except ValueError:
            return None


def hazard_ll(x, Z, c, tl, e, causes, ages, params):
    """The log-likelihood of proportional hazards written out: each cause's
    hazard ``exp(...)`` at each of the ``ages``, an infinite one after."""
    K, m = len(causes), ages.size
    beta = params[: K * Z.shape[1]].reshape(K, -1)
    d = np.exp(params[K * Z.shape[1] :].reshape(K, m))
    out = 0.0
    for i in range(len(x)):
        u = d * np.exp(beta @ Z[i])[:, None]
        every = u.sum(axis=0)
        met = ages > tl[i]
        before = np.exp(-np.cumsum(np.where(met, every, 0)))
        start = np.append(1.0, before)[:-1]
        if c[i] == 1:
            out += np.sum(np.where(met & (ages <= x[i, 0]), -every, 0))
            continue
        k = causes.index(None if e is None else e[i])
        low = x[i, 0] - (c[i] == 0) * 1e-9
        inside = (ages > low) & (ages <= x[i, 1])
        share = np.where(every > 0, u[k] / every, 0)
        out += np.log(np.sum((start * share * -np.expm1(-every))[inside]))
    return out


def best_of_a_search(rng, x, Z, keywords, start, tries=4):
    """The highest log-likelihood a general search finds, with a hazard at
    every age at which anything is known."""
    c, e = keywords["c"], keywords.get("e")
    tl = keywords.get("tl", np.full(len(x), -inf))
    causes = [None] if e is None else sorted({v for v in e if v})
    ages = np.unique(x[c != 1])
    size = len(causes) * Z.shape[1]
    shape = (len(causes), ages.size)

    def loss(params):
        with np.errstate(all="ignore"):
            value = hazard_ll(x, Z, c, tl, e, causes, ages, params)
        return -value if np.isfinite(value) else 1e10

    best = -inf
    for k in range(tries):
        beta = start if k % 2 == 0 else rng.normal(size=size)
        logs = np.log(rng.exponential(0.5, shape)).ravel()
        found = minimize(
            loss,
            np.r_[beta, logs],
            method="L-BFGS-B",
            bounds=[(-20, 20)] * size + [(-30, 6)] * logs.size,
        )
        best = max(best, -found.fun)
    return best


@pytest.mark.parametrize(
    "kind, causes", [("wide", 1), ("exact", 1), ("exact late", 1)]
)
def test_one_cause_is_proven_and_no_search_goes_higher(kind, causes):
    rng = np.random.default_rng([20261226, len(kind)])
    proven = 0
    for _ in range(14):
        x, Z, keywords = sample(rng, kind, causes)
        model = quiet_fit(IntervalCoxPH, x, Z, keywords)
        if model is None or model.maximum != "verified":
            continue
        proven += 1
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
        found = best_of_a_search(
            rng, x, Z, keywords, np.nan_to_num(model.beta), 2
        )
        # (the search's hazards are at most e^6)
        assert found <= model.log_likelihood + model.maximum_gap + 1e-7
    assert proven >= 8


@pytest.mark.parametrize("kind", ["exact", "exact late"])
def test_several_causes_at_known_ages_are_proven(kind):
    rng = np.random.default_rng([20261227, len(kind)])
    proven = 0
    for _ in range(12):
        x, Z, keywords = sample(rng, kind, 2)
        # (one interval that holds one age alone asks for the full
        # likelihood)
        x[0], keywords["c"][0], keywords["e"][0] = [6.5, 7.0], 2, "a"
        if "tl" in keywords:
            keywords["tl"][0] = -inf
        model = quiet_fit(CoxPH, x, Z, keywords)
        if model is None or model.maximum != "verified":
            continue
        assert model.estimator == "NPMLE"
        proven += 1
        found = best_of_a_search(
            rng, x, Z, keywords, np.nan_to_num(model.betas.ravel()), 2
        )
        assert found <= model.log_likelihood + model.maximum_gap + 1e-7
    assert proven >= 4


def test_the_gap_holds_beside_the_fit():
    """At points beside the fit the gap is at least what they are short."""
    rng = np.random.default_rng(20261228)
    checked = 0
    for _ in range(60):
        x, Z, keywords = sample(rng, "wide")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            data = interval_cox._validate(x, Z, keywords["c"], None, None)
            kept = np.setdiff1d(
                np.arange(Z.shape[1]), interval_cox._aliased(data)[0]
            )
            fit = interval_cox._Fit(data, kept, 1e-10)
        rows = concave.rows_of_atoms(fit.atoms, data.n)
        beta, d = fit.solution.beta, fit.solution.d
        for size in (1e-5, 1e-4):
            b = beta + size * rng.normal(size=beta.size)
            e = d * np.exp(size * rng.normal(size=d.size))
            gap = concave.shortfall(rows, fit.lik.Z, b, e)
            if gap is not None:
                checked += 1
                short = fit.solution.value - fit.lik.value(b, e)
                assert short <= gap + 1e-12
    assert checked > 40


def test_a_baseline_hazard_moved_to_its_run_s_start_is_no_maximum():
    """A held increment that ought to rise is not passed over: the fit with
    all the hazard of an interval held at 0 that the maximum has is not
    proven."""
    x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5], [7, 7], [1, 4]]
    data = interval_cox._validate(
        x, np.arange(8.0) % 3, [2, 2, 2, 2, 2, 0, 1, 2], None, None
    )
    fit = interval_cox._Fit(data, np.array([0]), 1e-10)
    rows = concave.rows_of_atoms(fit.atoms, data.n)
    beta, d = fit.solution.beta, fit.solution.d
    assert concave.shortfall(rows, fit.lik.Z, beta, d) is not None
    for j in np.flatnonzero(d > 0):
        held = d.copy()
        held[j] = 0.0
        assert concave.shortfall(rows, fit.lik.Z, beta, held) is None


def test_proportional_odds_is_proven_and_no_search_goes_higher():
    rng = np.random.default_rng(20261229)
    proven = 0
    for _ in range(60):
        x, Z, keywords = sample(rng, "exact")
        model = quiet_fit(ProportionalOdds, x[:, 0], Z, keywords)
        if model is None:
            continue
        proven += 1
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= PROVEN_WITHIN
        c, n = keywords["c"], np.ones(len(x))
        used = ~np.isnan(model.beta)
        lik = odds._POLikelihood(
            x[:, 0], c, n, np.full(len(x), -inf), Z[:, used]
        )
        size = int(used.sum())

        def loss(params):
            with np.errstate(all="ignore"):
                value = lik.value(params[size:], params[:size])
            return -value if np.isfinite(value) else 1e10

        for _ in range(2):
            found = minimize(loss, rng.normal(size=size + lik.m))
            top = model.log_likelihood + model.maximum_gap
            assert -found.fun <= top + 1e-9
    assert proven >= 30


def test_the_gap_of_proportional_odds_holds_beside_the_fit():
    rng = np.random.default_rng(20261230)
    checked = 0
    for _ in range(60):
        N = int(rng.integers(5, 40))
        Z = rng.normal(size=(N, 2))
        x = rng.integers(1, 9, N).astype(float)
        c = (rng.random(N) < 0.3).astype(int)
        n = rng.integers(1, 4, N).astype(float)
        if not np.any(c == 0):
            continue
        tl = np.full(N, -inf)
        lik = odds._POLikelihood(x, c, n, tl, Z)
        with np.errstate(all="ignore"):
            u, _ = odds._inner(lik, np.zeros(2), lik.start(x, n, tl), 1e-12)
            gamma, u, der, _, _, _ = odds._profile_fit(
                lik, u, np.zeros(2), 1e-9, 50
            )
            for size in (1e-4, 1e-3, 1e-2):
                v = u + size * rng.normal(size=u.size)
                g = gamma + size * rng.normal(size=2)
                gap = _shortfall(lik, v, g)
                if gap is not None:
                    checked += 1
                    short = der["value"] - lik.value(v, g)
                    assert short <= gap + 1e-10
    assert checked > 60


def test_one_failure_age_has_a_maximum_under_proportional_odds():
    """With one step in the baseline the tridiagonal solver has one unknown,
    which it did not take: such data were said to have no maximum."""
    x = [4, 3, 4, 3, 5, 3, 4]
    Z = [[1, 2], [1, 0], [1, 2], [1, 1], [1, 2], [0, 1], [1, 2]]
    c = [1, 1, 1, 0, 1, 0, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = ProportionalOdds.fit(x, Z, c=c)
    assert model.maximum == "verified"
    assert np.all(np.isfinite(model.standard_errors()))
    # (a constant covariate: the baseline alone)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone = ProportionalOdds.fit([1, 2, 2, 3], [1, 1, 1, 1], [0, 1, 1, 1])
    # one failure among four seen at it: G = 1/4 maximises g / (1 + g)^5
    assert alone.maximum == "verified"
    np.testing.assert_allclose(alone.G0[0], 0.25, rtol=1e-8)


def test_an_infinite_last_hazard_does_not_hide_a_maximum():
    """No unit ran through the last failures' ages, so the baseline there is
    best infinite. The information read off so far out said that the
    coefficient had run off, which the units compared rule out."""
    x = [
        *([4, 7], [4, 5], [6, 8], [6, 6], [2, 2], [2, 2]),
        *([4, 5], [6, 7], [6, 6], [2, 5], [4, 4], [5, 5]),
    ]
    Z = [1, 1, 1, 2, 2, 0, 0, 0, 1, 1, 0, 2]
    c = [2, 2, 2, 1, 1, 1, 2, 2, 1, 2, 0, 1]
    tl = [-inf, -inf, 4, -inf, 0, 1, -inf, -inf, -inf, -inf, 3, 3]
    assert answer("hazards", x, Z, c=c, tl=tl).exists is True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = IntervalCoxPH.fit(x, Z, c=c, tl=tl)
    assert model.maximum in ("verified", "not proven")
    assert np.isfinite(model.standard_errors()[0])


@pytest.mark.parametrize("kind", ["wide", "exact late", "odds"])
def test_where_the_likelihood_is_concave_the_data_decide(kind):
    """Data are refused, or have a maximum that the fit is proven to have
    reached, but for a few whose maximum is far out; and but for those that
    leave a coefficient out of the likelihood."""
    rng = np.random.default_rng([20261231, len(kind)])
    seen, short = {True: 0, False: 0}, 0
    for _ in range(80):
        x, Z, keywords = sample(rng, kind)
        fitter, name = IntervalCoxPH, "hazards"
        if kind == "odds":
            x, fitter = x[:, 0], ProportionalOdds
            name = "odds"
        try:
            found = answer(name, x, Z, **keywords)
        except ValueError:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if found.exists is False:
                seen[False] += 1
                with pytest.raises(ValueError):
                    fitter.fit(x, Z, **keywords)
            elif found.exists:
                seen[True] += 1
                model = fitter.fit(x, Z, **keywords)
                # (a maximum far out, in data all but separated)
                short += model.maximum != "verified"
                assert model.maximum != "no finite maximum"
    assert seen[True] >= 30 and seen[False] > 0
    assert short <= seen[True] // 20


@pytest.mark.parametrize("causes, window", [(1, False), (2, False), (1, True)])
def test_a_maximum_that_is_proven_to_exist_is_not_at_infinity(causes, window):
    """Where the units compared bound the coefficient, the profile far out
    is below what it is closer in (not always below the fit, which may be at a
    lower peak). The covariate is a whole number, as the distance at which it
    is bounded goes as one over the smallest difference."""
    rng = np.random.default_rng([20270101, causes, window])
    seen = 0
    for _ in range(12):
        x, Z, keywords = sample(rng, "wide late", causes)
        Z = np.round(Z[:, :1])
        if window:
            c = keywords["c"]
            late = x[:, 1] + rng.integers(0, 3, len(x))
            keywords["tr"] = np.where(
                (c != 1) & (rng.random(len(x)) < 0.4), late, inf
            )
        try:
            found = answer("cox", x, Z, **keywords)
        except ValueError:
            continue
        if not found.exists:
            continue
        model = quiet_fit(CoxPH, x, Z, keywords)
        if getattr(model, "estimator", "") != "NPMLE":
            continue
        assert model.maximum != "no finite maximum"
        seen += 1
        lik = its_likelihood(model)
        if not lik.n_free:
            continue
        # (much further out the hazards are past what their sums can hold)
        beta = np.repeat(np.linspace(-10, 10, 11)[:, None], lik.K, axis=1)
        if lik.K > 1:
            beta[:, 1:] = 0.0
        with np.errstate(all="ignore"):
            along = np.array(
                [
                    engine_profile(lik, b.reshape(-1, 1), lik.start())
                    for b in beta
                ]
            )
        top = np.max(along[1:-1])
        assert along[0] < top and along[-1] < top
    assert seen > 0


def its_likelihood(model):
    from surpyval.univariate.regression.proportional_hazards import (
        _cs_npmle as engine,
    )

    rows = model._fit_data
    s = engine.build(
        rows.xl,
        rows.xr,
        rows.cause,
        rows.n,
        rows.tl,
        rows.tr,
        len(model.causes),
    )
    return engine.Likelihood(s, rows.Z - rows.Z.mean(axis=0))


def engine_profile(lik, beta, theta):
    from surpyval.univariate.regression.proportional_hazards import (
        _cs_npmle as engine,
    )

    return engine.profile(lik, beta, theta, tol=1e-9).value


def test_separated_data_have_none():
    x, group = [1, 2, 3, 3], [0, 0, 1, 1]
    c = [0, 0, 1, 1]
    for name in ("hazards", "odds"):
        assert answer(name, x, group, c=c).exists is False
    with pytest.raises(NoFiniteMaximumError):
        IntervalCoxPH.fit(x, group, c=c)


def test_what_is_not_known_to_be_concave_is_not_proven():
    """An entry inside a failure's interval, a closing window, causes that
    share an interval, and proportional odds with late entry."""
    Z = np.array([0.0, 1, 0, 1, 0, 1, 1, 0, 0, 1])
    x = np.array(
        [
            *([1.0, 4], [2, 6], [3, 3], [5, 5], [2, 7]),
            *([6, 6], [7, 7], [4, 4], [6, 8], [1, 3]),
        ]
    )
    c = np.array([2, 2, 0, 0, 2, 0, 1, 1, 2, 2])
    tl = np.array([-inf, -inf, 2, 3, -inf, 4, 2, -inf, 5, -inf])
    late = IntervalCoxPH.fit(x, Z, c=c, tl=tl)
    assert (late.maximum, late.maximum_gap) == ("not proven", None)
    tr = np.array([inf, inf, 5, 6, inf, inf, inf, inf, inf, inf])
    closing = CoxPH.fit(x, Z, c=c, tr=tr)
    assert (closing.maximum, closing.maximum_gap) == ("not proven", None)
    e = np.array([*"aababb", None, None, *"ba"], dtype=object)
    causes = quiet_fit(CoxPH, x, Z, {"c": c, "e": e})
    assert causes.maximum_gap is None
    entered = ProportionalOdds.fit(
        [1, 2, 3, 4, 5, 6, 3, 5, 6, 2],
        Z,
        c=[0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
        tl=tl,
    )
    assert (entered.maximum, entered.maximum_gap) == ("not proven", None)


def test_proportional_odds_with_late_entry_can_have_two_peaks():
    """One unit fails at 1 and four at 2, entered in between. Each part of
    the likelihood is at most 1/4, which all reach at a coefficient of 0; the
    profile falls to either side, and rises to the same height again as the
    coefficient grows."""
    x = np.array([1.0, 2, 2, 2, 2])
    Z = np.array([[0.0], [1], [1], [2], [2]])
    tl = np.array([-inf, 1.5, 1.5, 1.5, 1.5])
    lik = odds._POLikelihood(x, np.zeros(5, int), np.ones(5), tl, Z)

    def profile(gamma):
        with np.errstate(all="ignore"):
            return odds._inner(lik, np.array([gamma]), np.zeros(2), 1e-10)[1][
                "value"
            ]

    top = -5 * np.log(4)
    assert profile(0.0) == pytest.approx(top, abs=1e-9)
    assert profile(1.0) < top - 0.008
    assert profile(12.0) == pytest.approx(top, abs=1e-4)


def test_the_proof_is_saved_and_not_kept_by_other_coefficients():
    x, group = [1, 2, 3, 4, 5, 6], [0, 1, 0, 1, 1, 0]
    model = ProportionalOdds.fit(x, group)
    assert model.maximum == "verified"
    again = type(model).from_dict(model.to_dict())
    assert again.maximum_gap == model.maximum_gap
    assert model.with_params([0.1]).maximum_gap is None
    hazards = IntervalCoxPH.fit(x, group)
    assert hazards.maximum == "verified"
    assert hazards.with_params([0.1]).maximum_gap is None


@pytest.mark.parametrize("fitter", [IntervalCoxPH, CoxPH])
def test_a_coefficient_that_drops_out_is_said_to(fitter):
    """The two intervals share the ages 1 to 2, at which both may have
    failed: nothing compares the two units, and any coefficient is as good.
    The fit said that it ran off."""
    with pytest.warns(UserWarning, match="equally good") as said:
        model = fitter.fit([[0, 2], [1, 3]], [0, 1], c=[2, 2])
    assert len(said) == 1
    assert np.isnan(model.params[0])
    assert model.maximum != "no finite maximum"
    assert model.maximum_exists is True


def test_only_the_column_that_drops_out_does():
    x, Z = [1, 2, 3], np.array([[1.0, 5], [0, 5], [2, 5]])
    with pytest.warns(UserWarning, match="constant column"):
        constant = IntervalCoxPH.fit(x, Z)
    # The last unit's second covariate is its own, and it is compared with
    # nothing: no other had failed by the age at which it was running
    x = [1, 2, 3, 0.5]
    Z = np.array([[1.0, 5], [0, 5], [2, 5], [1, 7]])
    with pytest.warns(UserWarning, match="equally good"):
        model = IntervalCoxPH.fit(x, Z, c=[0, 0, 0, 1])
    for each in (constant, model):
        np.testing.assert_array_equal(np.isnan(each.beta), [False, True])
        assert each.maximum == "verified"


def test_a_coefficient_that_drops_out_changes_no_likelihood():
    """Moved to any value, the likelihood with its best baseline stays."""
    rng = np.random.default_rng(20270106)
    seen = 0
    for i in range(300):
        kind = ("wide", "wide late", "exact late")[i % 3]
        x, Z, keywords = sample(rng, kind)
        x, Z = x[:4], Z[:4, :1]
        keywords = {name: v[:4] for name, v in keywords.items()}
        try:
            data = interval_cox._validate(
                x, Z, keywords["c"], None, keywords.get("tl")
            )
        except ValueError:
            continue
        if np.ptp(Z) == 0 or not interval_cox._unused(data).size:
            continue
        with np.errstate(all="ignore"):
            fit = interval_cox._Fit(data, np.array([0]), 1e-10)
            tops = [fit.profile_value(np.array([b])) for b in (-2.0, 0, 1.5)]
        seen += 1
        np.testing.assert_allclose(tops, tops[1], atol=1e-6)
    assert seen > 0


def test_a_segment_of_best_answers_is_not_said_to_be_one():
    """The curve can take up any coefficient from -0.46 to 0.54: a best
    answer exists, and no single one."""
    x, Z = [[1, 1], [1, 3], [3, 3], [2, 2], [2, 2]], [0, 0, 0, 1, 1]
    model = IntervalCoxPH.fit(x, Z, c=[-1, 2, 1, -1, 1])
    assert model.maximum == "not proven"
    assert model.maximum_exists is True
    top = -3 * np.log(3) - 2 * np.log(2)
    assert model.log_likelihood == pytest.approx(top, abs=1e-9)
    fit = interval_cox._Fit(model._fit_data, np.array([0]), 1e-10)
    for beta, there in ((-0.45, True), (0.53, True), (-0.6, False)):
        value = fit.profile_value(np.array([beta]))
        assert (value > top - 1e-7) == there


def test_several_causes_are_not_proven_where_the_places_matter():
    """Cause a fails between 18 and 21, and b at 19 inside that. The fit lets
    a's baseline rise after 19 alone; one that rises before is better by 2.25.
    The fit was said to be the maximum."""
    x = np.array(
        [
            *([25.0, 25], [4, 4], [16, 21], [18, 24]),
            *([28, 38], [14, 14], [8, 8], [19, 19]),
        ]
    )
    Z = np.array([-0.1, 1.3, 1, -1, 0.6, 1.2, 0.7, -1])[:, None]
    c = np.array([1, 0, 2, 2, 2, -1, 0, 0])
    n = np.array([2, 1, 300, 1, 1, 1, 1, 1])
    e = np.array([None, *"baaaabb"], dtype=object)
    model = CoxPH.fit(x, Z, c=c, n=n, e=e)
    assert (model.maximum, model.maximum_gap) == ("not proven", None)
    answer = model.maximum_check()
    assert answer.status in ("exists", "not known")
    assert "rises elsewhere" in answer.why
    ages = np.array([4, 8, 14, 18.5, 19, 21, 38])
    better = np.full((2, 7), 1e-300)
    better[0, [1, 3, 6]] = 2e-4, 0.4604, 54.6
    better[1, [0, 1, 4]] = 0.0132, 0.0133, 0.2118
    params = np.r_[2.7074, -1.5629, np.log(better).ravel()]
    seen = np.where(c == -1, 2, c)
    x[5, 0] = 0
    there = sum(
        n[i]
        * hazard_ll(
            *(x[[i]], Z[[i]], seen[[i]], np.array([-inf]), e[[i]]),
            *(["a", "b"], ages, params),
        )
        for i in range(8)
    )
    assert there > model.log_likelihood + 2


def test_what_places_do_not_matter():
    apart = concave.places_do_not_matter
    low, high = np.array([1.0, 3, 5]), np.array([3.0, 3, inf])
    assert not apart(low, high, np.array([0, 1, -1]))
    assert apart(low, high, np.array([0, 0, -1]))
    # (3, 6] does not hold 3
    low, high = np.array([3.0, 3]), np.array([6.0, 3])
    assert apart(low, high, np.array([0, 1]))
    assert not apart(low, high, np.array([-1, 0]))
    assert not apart(np.array([1.0, 2]), np.array([3.0, 4]), np.array([0, 1]))


TIMES, TWO = [1, 2, 3, 4, 5, 6], [0, 1, 0, 1, 0, 1]
SPLIT = [1, 1, 1, 0, 0, 0]


@pytest.mark.parametrize("Z", [TWO, SPLIT])
@pytest.mark.parametrize("l1_ratio", [0.0, 0.5, 1.0])
def test_nothing_is_claimed_of_a_penalised_fit(Z, l1_ratio):
    # The theorems are about the likelihood. With a penalty something else
    # is maximised, which has a best answer on separated data too
    model = ProportionalOdds.fit(TIMES, Z, penalizer=0.5, l1_ratio=l1_ratio)
    for each in (model, type(model).from_dict(model.to_dict())):
        assert (each.maximum, each.maximum_gap) == ("not proven", None)
        assert each.maximum_exists is None
        assert each.maximum_check().status == "not known"


def test_a_penalty_refuses_only_what_it_does_not_hold():
    Z = np.c_[SPLIT, TWO]
    model = ProportionalOdds.fit(TIMES, Z, penalizer=[0.5, 0])
    assert np.all(np.isfinite(model.beta))
    assert model.maximum_exists is None
    with pytest.raises(NoFiniteMaximumError):
        ProportionalOdds.fit(TIMES, Z, penalizer=[0, 0.5])


@pytest.mark.parametrize(
    "option",
    [
        {"w": [1, 2, 0.5, 1, 1, 3]},
        {"strata": [0, 0, 0, 1, 1, 1]},
        {"time_interaction": {0: "log"}},
        {"penalizer": 0.1},
        {"firth": True},
    ],
)
def test_the_full_likelihood_is_the_only_one_fitted(option):
    # The proofs read the rows alone, so that an option which changes the
    # likelihood must not reach them: CoxPH refuses it with such rows
    x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5]]
    with pytest.raises(ValueError, match="full likelihood|partial likel"):
        CoxPH.fit(x, TWO, c=[2, 2, 2, 2, 2, 0], **option)
    with pytest.raises(ValueError):
        CoxPH.fit(TIMES, TWO, tr=[7, 7, 8, 8, 9, 9], **option)


def test_nothing_is_claimed_where_truncation_breaks_the_theorem():
    # Late entry after the first failure: Theorem 8 is without it. (That
    # there is a best answer is Theorem 6, which has it.)
    late = ProportionalOdds.fit(TIMES, TWO, tl=[0, 0, 2, 1, 0, 3])
    assert (late.maximum, late.maximum_gap) == ("not proven", None)
    assert late.maximum_check().status == "exists"
    # A window that ends before the last failure: Theorem 7 is without it
    cut = CoxPH.fit(TIMES, TWO, tr=[2, 3, 7, 7, 7, 7])
    assert (cut.maximum, cut.maximum_gap) == ("not proven", None)
    assert cut.maximum_check().status in ("exists", "not known")


def test_counts_are_part_of_the_likelihood_proven():
    x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5]]
    Z, c = [0.3, 1, 0, 2, 0.5, 1.5], np.array([2, 2, 2, 2, 2, 0])
    n = np.array([1, 2, 1, 3, 1, 2])
    whole = IntervalCoxPH.fit(x, Z, c=c, n=n)
    rows = np.repeat(np.arange(6), n)
    each = IntervalCoxPH.fit(np.array(x)[rows], np.array(Z)[rows], c=c[rows])
    assert whole.maximum == each.maximum == "verified"
    assert abs(whole.log_likelihood - each.log_likelihood) < 2e-6


def test_an_answer_names_its_theorem():
    x = [[0, 2], [1, 3], [2, 5], [4, 6], [3, 8], [5, 5]]
    c = [2, 2, 2, 2, 2, 0]
    page = "proofs/semiparametric: Theorem"
    late = dict(tl=[0, 0, 1, 1, 1])
    windows = [[1, 4], [2, 6], [3, 3], [5, 5], [2, 7], [6, 6], [7, 7], [4, 5]]
    inside = IntervalCoxPH.fit(
        windows,
        [0, 1, 0, 1, 0, 0, 1, 1],
        c=[2, 2, 0, 0, 2, 0, 1, 2],
        tl=[0, 0, 2, 3, 0, 4, 2, 0],
    )
    for model, fit, best in (
        (IntervalCoxPH.fit(x, TWO, c=c), "s 3, 3a and 7", " 1"),
        (CoxPH.fit(x, TWO, c=c), "s 3, 3a and 7", " 1"),
        (
            IntervalCoxPH.fit([1, 2, 3, 2, 3], [1, 0, 2, 2, 0], **late),
            "s 3, 3b and 7",
            " 2",
        ),
        (ProportionalOdds.fit(TIMES, TWO), " 8", " 4"),
        (inside, "s 5 and 9", None),
        (
            ProportionalOdds.fit(TIMES, TWO, tl=[0, 0, 2, 1, 0, 3]),
            " 6",
            None,
        ),
    ):
        answer = model.maximum_check()
        assert answer.theorem == page + fit
        by = answer.exists_theorem
        assert by == (None if best is None else page + best)
        assert answer.maximum_exists is True
