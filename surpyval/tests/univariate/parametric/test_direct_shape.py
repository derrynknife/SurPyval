"""The Weibull fit without a search (``fitters.direct_shape``), against
arithmetic of many digits, the search, and the steps that go one way to the
same shape, whose theorems (``docs/proofs/weibull_one_way.rst``) are held
here too."""

import copy
import pickle
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests._helpers import a_law_of_ones_own
from surpyval.univariate.parametric import optimised_fit
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.univariate.parametric.fitters import direct_shape
from surpyval.univariate.parametric.fitters import mle as mle_module
from surpyval.univariate.regression._no_maximum import baseline_start
from surpyval.utils.no_maximum import fit_anyway

LAWS = ("Weibull", "Gumbel", "GumbelLEV")
RUNNING = {"Weibull": 1, "Gumbel": 1, "GumbelLEV": -1}


def sample(rng, law, n, share):
    """``n`` ages of ``law``, about ``share`` of them of running units (for
    a GumbelLEV, of units found failed), with counts."""
    x = 10.0 * rng.weibull(1.0, n) ** (1.0 / rng.uniform(0.5, 4.0))
    c = (rng.random(n) < share).astype(int)
    c[:2] = 0
    if law != "Weibull":
        x = np.log(x)
    if law == "GumbelLEV":
        x = -x
    return {"x": x, "c": c * RUNNING[law], "n": rng.integers(1, 4, n)}


def shape(u, n, failures):
    """The shape, its gap and the evaluations, the failures being the first
    of the units."""
    found = direct_shape.shapes_of(u, np.arange(len(u)) < failures, n)
    wanted = (found.shape, found.gap, found.evaluations)
    return tuple(float(each[0]) for each in wanted)


def newton(u, n, b, shorter):
    """Where a step from ``b`` leads, by Theorem 2."""
    v = b * u
    w = n * np.exp(v - b * u.max())
    size, moment, rise = w.sum(), w @ u, (w * u) @ v
    p = b * moment - size
    return b - p / (rise + shorter * moment / size * p)


def root_of(u, n, near):
    """The root of ``P`` by ``near``, in 50 digits."""
    with localcontext() as ctx:
        ctx.prec = 50
        u, n = [Decimal(float(v)) for v in u], [Decimal(int(v)) for v in n]
        b = Decimal(near)
        for _ in range(5):
            w = [k * (b * v).exp() for k, v in zip(n, u)]
            p = sum(each * (b * v - 1) for each, v in zip(w, u))
            b -= p / (b * sum(each * v * v for each, v in zip(w, u)))
        return b


def lowest(f, bend, low, high, steps):
    """A number that ``f`` is not below on ``[low, high]``, its second
    derivative being at most ``bend`` in size: no chord is further from the
    function than ``bend h^2 / 8``."""
    v = np.linspace(low, high, steps + 1)
    return np.min(f(v)) - bend * (v[1] - v[0]) ** 2 / 8.0 - 1e-12


def test_the_two_inequalities_for_a_failure():
    """Lemma 1 (a): below -40 the terms in ``e^v`` are below 1e-10 and the
    others above 40, and above 4 both rise."""

    def g(v):
        return np.exp(v) * (v**3 + v**2 - 8 * v + 8) - v

    def h(v):
        return np.exp(v) * (2 * v**2 - 6 * v + 6) - v

    # (the second derivative of e^v p is e^v (p + 2 p' + p''), here largest
    # at 4: 178 e^4 < 9,721 for the first and 38 e^4 for the second)
    assert lowest(g, 2e4, -40.0, 4.0, 2_000_000) >= 3.64
    assert lowest(h, 2e4, -40.0, 4.0, 2_000_000) >= 4.36


def test_the_two_inequalities_for_a_running_unit():
    """Lemma 1 (b), at its two ends; from 60 on both are below 1e-20."""

    def at_0(t):
        return -np.exp(-1 - t) * (t * (1 + t) ** 2 - 8 * (2 + t))

    def at_8(t):
        return -np.exp(-1 - t) * (t * (17 + t) ** 2 - 56 * (18 + t))

    # (by the same rule the second derivatives are below 600 here)
    assert lowest(at_0, 2e4, 0.0, 60.0, 2_000_000) >= -0.364
    assert lowest(at_8, 2e4, 0.0, 60.0, 2_000_000) >= -3.852


@pytest.mark.parametrize("ratio", [0.0, 1.0, 9.9, 10.1, 100.0, 3000.0])
def test_no_step_passes_the_root(ratio):
    """Theorem 2: from any start above the root every step goes down, and
    stays above it; ages over many decades, stopped early above all."""
    shorter = max(0.0, 0.5 * np.log(ratio / 10.0)) if ratio else 0.0
    for seed in range(30):
        rng = np.random.default_rng([2407, int(10 * ratio), seed])
        r = int(rng.integers(2, 6))
        m = int(ratio * r)
        u = np.r_[rng.normal(size=r), rng.uniform(-9.0, 1.5, m)]
        u -= u[:r].mean()
        n = np.ones(r + m)
        root = shape(u, n, r)[0]
        for start in (1.001, 1.3, 4.0, 40.0):
            b = start * root
            for _ in range(3000):
                after = newton(u, n, b, shorter)
                assert root * (1 - 1e-12) <= after <= b * (1 + 1e-12)
                if after > b * (1 - 1e-9):
                    break
                b = after
            assert b == pytest.approx(root, rel=1e-8)


def test_the_plain_steps_can_pass_the_root():
    """Why they are made shorter: many units stopped early."""
    # (three failures, the others running)
    u = np.r_[0.0, 0.0, 0.2, np.full(3000, -1.0)]
    u, n = u - 0.2 / 3, np.ones(len(u))
    root = shape(u, n, 3)[0]
    starts = np.linspace(1.01, 3.0, 40) * root
    assert any(newton(u, n, b, 0.0) < root * (1 - 1e-9) for b in starts)


@pytest.mark.parametrize("share", [0.0, 0.4, 0.97])
def test_the_root_is_right_to_the_last_digits(share):
    most = 0
    for seed in range(25):
        rng = np.random.default_rng([2407, 1, seed, int(100 * share)])
        data = sample(rng, "Weibull", 80, share)
        failed = data["c"] == 0
        y = np.log(data["x"])
        u = y - np.average(y[failed], weights=data["n"][failed])
        found = direct_shape.shapes_of(y, failed, data["n"])
        b, gap = float(found.shape[0]), float(found.gap[0])
        asked = float(found.evaluations[0])
        assert abs(float(root_of(u, data["n"], b) / Decimal(b)) - 1) < 1e-12
        assert 0 <= gap < 1e-20
        most = max(most, asked)
    assert most <= 6


def test_many_samples_at_once():
    """Each row of counts is a sample of its own: resamples, one of a single
    age, one without a failure and one with very many running units."""
    rng = np.random.default_rng([2407, 7])
    data = sample(rng, "Weibull", 25, 0.4)
    y, failed = np.log(data["x"]), data["c"] == 0
    n = rng.multinomial(25, np.full(25, 0.04), size=60).astype(float)
    n[0] = 7.0 * (np.arange(25) == np.flatnonzero(failed)[1])
    n[1] = np.where(failed, 0.0, 1.0)
    n[2] = np.where(failed, 1.0, 1e9)  # (many running units are no bar)
    together = direct_shape.shapes_of(y, failed, n)
    assert np.isnan(together.shape[:2]).all()
    assert np.isfinite(together.shape[2:]).all()
    for i in range(len(n)):
        alone = n[i] > 0
        one = direct_shape.shapes_of(y[alone], failed[alone], n[i][alone])
        np.testing.assert_allclose(one.shape[0], together.shape[i], rtol=1e-12)


@pytest.mark.parametrize(
    "y, n, best",
    [
        ([-10.0, 0.0, 0.1], [1, 9998, 1], [1.0018688, 72.856072]),
        ([-1.0, 0.0, 0.05], [1, 398, 1], [1.0021367, 89.017067]),
    ],
)
def test_nearly_all_failures_at_one_age(y, n, best):
    """Samples on which a quicker formula jumps between two shapes for
    ever."""
    model = sp.Weibull.fit(np.exp(y), n=n)
    np.testing.assert_allclose(model.params, best, rtol=1e-7)
    assert model.maximum == "verified" and model.res.nfev <= 8


def test_where_the_usual_iteration_fails():
    """Taking 1 over the mean of ``u`` for the next shape, again and again,
    runs to a shape below 0 here."""
    model = sp.Weibull.fit(
        [1, 1.05, 1.1, 10, 1.1], c=[0] * 4 + [1], n=[1] * 4 + [52]
    )
    assert model.params[1] == pytest.approx(1.790799, rel=1e-6)
    assert model.maximum == "verified" and model.res.nfev <= 4


def test_any_data_take_few_looks():
    """Samples built to be hard: 3 to 6 ages, up to ten million units at one
    of them, those at some ages still running. The steps that go one way
    need up to 127 looks on such data; they end at the same shape."""
    rng, most = np.random.default_rng([2407, 9]), 0
    for _ in range(300):
        k = int(rng.integers(2, 6))
        u = np.r_[
            -(10 ** rng.uniform(-2, 2, k - 1)), 0, 10 ** rng.uniform(-3, 1)
        ]
        n = np.round(
            10 ** np.r_[rng.uniform(0, 3, k - 1), rng.uniform(0, 7, 2)]
        )
        failed = rng.random(k + 1) < 0.6
        failed[rng.integers(k + 1)] = True
        found = direct_shape.shapes_of(u, failed, n)
        b, centre = float(found.shape[0]), float(found.centre[0])
        gap, looks = float(found.gap[0]), float(found.evaluations[0])
        if np.isnan(b):
            assert u.max() <= np.average(u[failed], weights=n[failed]) + 1e-12
            continue
        assert 0 <= gap < 1e-15 * n.sum()
        most = max(most, looks)
        running = n[~failed].sum() / n[failed].sum()
        shorter = max(0.0, 0.5 * np.log(max(running, 1e-9) / 10.0))
        if shorter <= 8:
            # (one step from a little above ends a little nearer)
            after = newton(u - centre, n, b * (1 + 1e-6), shorter)
            assert b * (1 - 1e-12) <= after <= b * (1 + 1e-6)
    assert 5 <= most <= 12


@pytest.mark.parametrize(
    "u, n",
    [
        ([0, 2.1564913784618405, 5.222285793437606], [47942514, 192, 30]),
        ([0, 1, 2.0184546037553073], [3154089611, 9, 2]),
        ([0, 1, 3.1871888571336036], [506652842, 2, 2]),
        ([0, 1, 4.015145936142337], [59332104890, 93, 125]),
    ],
)
def test_near_the_answer_only_a_step_that_is_sure_is_taken(u, n, monkeypatch):
    """Data with a look near the answer (its size ``q`` at most 1/4) where
    ``b`` times the mean is far below 0: Halley's step in the log of ``b``
    has no limit near -0.86 (``weibull_direct_late``, "Good proposals"). The
    next look is at Newton's place, each look gets nearer from there, and the
    answer is the root to its last digits."""
    looks, look = [], direct_shape._look

    def seen(u, n, top, b):
        at = look(u, n, top, b)
        size = float(b[0] * at.mean[0])
        near = (b[0] * np.ptp(u[0]) + 6.0) * abs(size) / b[0] ** 2
        looks.append((b[0], size, near / at.second[0], at))
        return at

    monkeypatch.setattr(direct_shape, "_look", seen)
    failed, n = np.array([False, True, True]), np.array(n, dtype=float)
    found = direct_shape.shapes_of(np.array(u), failed, n)
    bites = 0
    for (b, size, near, at), after in zip(looks, looks[1:]):
        if near > 0.25:
            continue
        assert after[2] <= 0.94 * near
        if abs(size) > 0.5:
            bites += 1
            newton_s = b - at.mean[0] / at.second[0]
            assert after[0] == pytest.approx(newton_s, rel=1e-14)
    assert bites == 1 and len(looks) <= 10
    centre = np.average(u[1:], weights=n[1:])
    b = float(found.shape[0])
    root = root_of(np.array(u) - centre, n, b)
    assert b == pytest.approx(float(root), rel=1e-13)
    assert 0 <= found.gap[0] < 1e-15 * n.sum()


def test_two_failures_have_a_formula():
    model = sp.Weibull.fit([5.0, 8.0])
    # (the root of tanh v = 1 / v is 1.19968)
    assert model.params[1] * np.log(8 / 5) == pytest.approx(
        2 * 1.1996786402577338, rel=1e-13
    )


@pytest.mark.parametrize("law", LAWS)
@pytest.mark.parametrize("share", [0.0, 0.5])
def test_a_fit_is_what_the_search_found(law, share, monkeypatch):
    for seed in range(8):
        rng = np.random.default_rng([2407, 2, seed])
        data = sample(rng, law, int(rng.integers(5, 60)), share)
        direct = getattr(sp, law).fit(**data)
        assert direct.optimizer == "direct"
        with monkeypatch.context() as patch:
            patch.setattr(mle_module, "_without_a_search", lambda model: None)
            searched = getattr(sp, law).fit(**data)
        assert searched.optimizer != direct.optimizer
        assert direct.maximum == searched.maximum == "verified"
        assert 0 <= direct.maximum_gap < 1e-9
        # (never less likely)
        tiny = 1e-12 * max(1.0, abs(searched.neg_ll()))
        assert direct.neg_ll() <= searched.neg_ll() + tiny
        np.testing.assert_allclose(direct.params, searched.params, rtol=1e-4)
        np.testing.assert_allclose(
            direct.standard_errors(), searched.standard_errors(), rtol=1e-3
        )
        # (the search's own are worked out when they are asked for)
        assert direct.res.success and searched.res.success
        assert set(vars(direct)) == set(vars(searched))


@pytest.mark.parametrize("law", LAWS)
def test_the_covariance_is_the_inverse_information(law):
    data = sample(np.random.default_rng([2407, 3]), law, 30, 0.4)
    model = getattr(sp, law).fit(**data)

    def f(*p):
        return model.dist._neg_ll_func(model.surv_data, *p, 0.0, 0.0, 1.0)

    step, information = 1e-4 * np.abs(model.params), np.empty((2, 2))
    for i in range(2):
        for j in range(2):
            e, d = np.eye(2)[i] * step, np.eye(2)[j] * step
            p = model.params
            information[i, j] = (
                f(*(p + e + d))
                - f(*(p + e - d))
                - f(*(p - e + d))
                + f(*(p - e - d))
            ) / (4 * step[i] * step[j])
    np.testing.assert_allclose(
        np.linalg.inv(information), model.covariance(), rtol=1e-5
    )


def test_a_gumbel_is_a_weibull_in_the_logs():
    data = sample(np.random.default_rng([2407, 4]), "Weibull", 40, 0.3)
    alpha, beta = sp.Weibull.fit(**data).params
    y, c, n = np.log(data["x"]), data["c"], data["n"]
    np.testing.assert_allclose(
        sp.Gumbel.fit(y, c=c, n=n).params, [np.log(alpha), 1 / beta]
    )
    np.testing.assert_allclose(
        sp.GumbelLEV.fit(-y, c=-c, n=n).params, [-np.log(alpha), 1 / beta]
    )


def test_the_scale_of_the_ages_does_not_matter():
    data = sample(np.random.default_rng([2407, 5]), "Weibull", 30, 0.3)
    alpha, beta = sp.Weibull.fit(**data).params
    for k in (1e-30, 1e-3, 1e30):
        model = sp.Weibull.fit(k * data["x"], c=data["c"], n=data["n"])
        np.testing.assert_allclose(model.params, [k * alpha, beta], rtol=1e-12)


def test_ages_next_to_one_another():
    """The logs of these ages agree in the first eight digits."""
    apart = np.array([0.0, 1.0, 3.0, 4.0, 9.0])
    model = sp.Weibull.fit(1e6 + 2.0**-10 * apart)
    # (a Gumbel in ages counted from the first of them, nearly)
    mu, sigma = sp.Gumbel.fit(2.0**-10 * apart).params
    assert model.maximum == "verified"
    np.testing.assert_allclose(
        [model.params[0] - 1e6, model.params[0] / model.params[1]],
        [mu, sigma],
        rtol=1e-6,
    )


@pytest.mark.parametrize(
    "x, c", [([5, 5, 5], None), ([5, 7], [1, 0]), ([5, 5, 5], [0, 0, 1])]
)
def test_data_without_a_best_shape_are_refused_as_before(x, c):
    data = sp.SurpyvalData(x, c=c)
    assert direct_shape.solve(sp.Weibull, data) is None
    with pytest.raises(ValueError, match="has no maximum on this data"):
        sp.Weibull.fit(x, c=c)


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "options",
    [
        {"tr": 40.0},
        {"c": [0, 0, -1, 0, 0]},
        {"offset": True},
        {"lfp": True},
        {"fixed": {"beta": 2.0}},
        {"how": "MSE"},
        {"hr": 2.0},
    ],
    ids=lambda options: next(iter(options)),
)
def test_other_fits_are_searched_for(options):
    # (with an offset these ages leave no peak: a plain fit refuses them)
    with fit_anyway():
        model = sp.Weibull.fit([3.0, 5.0, 8.0, 9.0, 12.0], **options)
    assert model.optimizer != "direct"


def test_a_law_of_the_users_own_is_searched_for(monkeypatch):
    x = [3.0, 5.0, 8.0, 9.0, 12.0]
    assert a_law_of_ones_own(sp.Weibull).fit(x).optimizer != "direct"

    # A function of ours that is replaced: the likelihood is another one
    real = Weibull_.log_df

    def doubled(self, x, alpha, beta):
        return real(self, x, alpha, beta) - 0.1 * beta

    monkeypatch.setattr(Weibull_, "log_df", doubled)
    assert sp.Weibull.fit(x).optimizer != "direct"


def test_a_bootstrap_takes_the_same_way():
    x = 10.0 * np.random.default_rng([2407, 6]).weibull(1.5, 30)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        boot = sp.Weibull.fit(x).bootstrap(20, random_state=1)
    assert {m.optimizer for m in boot.models} == {"direct"}


def watched(rng, n, kind):
    """``n`` units watched up to ``x`` from ``entry`` on: ``"some"`` of them
    late, ``"all"``, or all for a very ``"short"`` time."""
    x = 10.0 * rng.weibull(1.0, 40 * n) ** (1.0 / rng.uniform(0.5, 4.0))
    entry = rng.uniform(0.0, np.quantile(x, rng.uniform(0.1, 0.7)), 40 * n)
    if kind == "some":
        entry[rng.random(40 * n) < 0.5] = 0.0
    if kind == "short":
        entry = x * (1.0 - 10.0 ** rng.uniform(-9.0, 0.0, 40 * n))
    keep = np.flatnonzero(x > entry)[:n]
    c = (rng.random(n) < 0.4).astype(int)
    c[0] = 0
    return x[keep], c, entry[keep]


def by_hand(x, c, entry, near, logs):
    """The shape, the variance of the failures' mean over the time watched,
    and the log of the best hazard at that mean, in 60 digits."""
    with localcontext() as ctx:
        ctx.prec = 60
        x, entry = ([Decimal(float(v)) for v in each] for each in (x, entry))
        if logs:
            x = [v.ln() for v in x]
            entry = [v.ln() if v > 0 else None for v in entry]
        failed = [v for v, code in zip(x, c) if code == 0]
        mean = sum(failed) / len(failed)
        ends = [(v - mean, 1) for v in x]
        ends += [(v - mean, -1) for v in entry if v is not None]
        b = Decimal(float(near))
        for _ in range(7):
            w = [sign * (b * v).exp() for v, sign in ends]
            size = sum(w)
            one = sum(k * v for k, (v, _) in zip(w, ends)) / size
            two = sum(k * v * v for k, (v, _) in zip(w, ends)) / size
            off, variance = one - 1 / b, two - one * one + 1 / (b * b)
            b -= off / variance
        size = sum(sign * (b * v).exp() for v, sign in ends)
        level = (len(failed) * b / size).ln()
        return float(b), float(variance), float(level), float(mean)


@pytest.mark.parametrize("kind", ["some", "all", "short"])
@pytest.mark.parametrize("law", ["Weibull", "Gompertz"])
def test_late_entry_is_right_to_the_last_digits(kind, law):
    solved = 0
    for seed in range(25):
        rng = np.random.default_rng([2407, 10, seed])
        x, c, entry = watched(rng, int(rng.integers(3, 40)), kind)
        found = direct_shape.solve(
            getattr(sp, law), sp.SurpyvalData(x, c=c, tl=entry)
        )
        if found is None:
            continue
        solved += 1
        logs = law == "Weibull"
        shape = found.params[1] if logs else found.params[0]
        b, variance, level, mean = by_hand(x, c, entry, shape, logs)
        failures = float(np.sum(c == 0))
        # (in standard errors)
        assert abs(shape - b) * np.sqrt(failures * variance) < 1e-10
        of_shape = found.covariance[1 - (not logs), 1 - (not logs)]
        assert of_shape * failures * variance == pytest.approx(1, rel=1e-9)
        if logs:
            place = np.exp(mean + (np.log(b) - level) / b)
            assert found.params[0] == pytest.approx(place, rel=1e-9)
        else:
            assert found.params[1] == pytest.approx(
                np.exp(level - b * mean), rel=1e-9
            )
        assert found.evaluations <= 20
    assert solved >= 15


@pytest.mark.parametrize("law", [*LAWS, "Gompertz"])
def test_late_entry_is_what_the_search_found(law, monkeypatch):
    """(For a Gompertz of a shape next to 0, 1e-9 to 1e-5 to a unit of age,
    the package's own log-likelihood rounds more: of 200 such fits 5 came out
    lower than the search's by up to 4.5e-8, where 60 digits show them right.
    A fit is called the best within 1e-6.)"""
    for seed in range(6):
        rng = np.random.default_rng([2407, 11, seed])
        x, c, entry = watched(rng, 40, ("some", "all")[seed % 2])
        rows = {"x": x, "c": c, "tl": entry}
        if law in ("Gumbel", "GumbelLEV"):
            with np.errstate(divide="ignore"):
                rows = {"x": np.log(x), "c": c, "tl": np.log(entry)}
        if law == "GumbelLEV":
            rows = {"x": -rows["x"], "c": -c, "tr": -rows["tl"]}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            direct = getattr(sp, law).fit(**rows)
            with monkeypatch.context() as patch:
                patch.setattr(mle_module, "_without_a_search", lambda _: None)
                searched = getattr(sp, law).fit(**rows)
        if direct.optimizer != "direct":
            assert direct.maximum == searched.maximum == "no finite maximum"
            continue
        assert direct.maximum == "verified"
        tiny = 1e-9 * max(1.0, abs(searched.neg_ll()))
        assert direct.neg_ll() <= searched.neg_ll() + tiny
        errors = direct.standard_errors()
        assert np.all(np.abs(direct.params - searched.params) < 0.01 * errors)
        np.testing.assert_allclose(
            errors, searched.standard_errors(), rtol=0.01
        )


def test_failures_that_come_too_early_have_no_best_weibull():
    """All entered late, and the middle of the time watched is after the
    mean of the failures (weibull_direct_late, Theorem 1 (c))."""
    data = sp.SurpyvalData([2.1, 9, 9, 9], c=[0, 1, 1, 1], tl=[2] * 4)
    assert direct_shape.solve(sp.Weibull, data) is None
    # (a Gompertz of these ages has one, whose hazard falls)
    assert direct_shape.solve(sp.Gompertz, data).params[0] < 0


def test_a_gompertz_can_rise_or_fall():
    rng = np.random.default_rng([2407, 12])
    u = rng.exponential(size=200)
    for shape in (-0.05, 0.2):
        with np.errstate(all="ignore"):
            life = np.log1p(shape * u / 0.1) / shape
        x = np.where(np.isfinite(life), np.minimum(life, 30.0), 30.0)
        model = sp.Gompertz.fit(x, c=(x == 30.0).astype(int))
        assert model.optimizer == "direct" and model.maximum == "verified"
        low, high = model.param_cb("shape")
        assert low < shape < high and low * high > 0


@pytest.mark.parametrize("law", ["Weibull", "Gompertz"])
@pytest.mark.parametrize("late", [False, True])
def test_zeros_split_off(law, late, monkeypatch):
    rng = np.random.default_rng([2407, 13, int(late)])
    x, c, entry = watched(rng, 30, "some")
    entry = np.where(late & (entry > 0), entry, -np.inf)
    rows = {
        "x": np.r_[np.zeros(6), x],
        "c": np.r_[np.zeros(6, int), c],
        "tl": np.r_[np.full(6, -np.inf), entry],
    }
    dist = getattr(sp, law)
    direct = dist.fit(zi=True, **rows)
    assert direct.optimizer == "direct" and direct.maximum == "verified"
    alone = dist.fit(x, c=c, tl=entry)
    np.testing.assert_allclose(direct.params, alone.params, rtol=1e-13)
    # (those who entered late say nothing of the zeros)
    share = 6 / (6 + np.sum(~np.isfinite(entry)))
    assert direct.f0 == pytest.approx(share, rel=1e-14)
    monkeypatch.setattr(mle_module, "_without_a_search", lambda _: None)
    searched = dist.fit(zi=True, **rows)
    assert direct.neg_ll() <= searched.neg_ll() + 1e-9
    np.testing.assert_allclose(
        direct.standard_errors(), searched.standard_errors(), rtol=1e-3
    )
    assert set(vars(direct)) == set(vars(searched))


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "rows",
    [
        {"x": [0, 3, 5, 9], "c": [0, 0, 0, -1]},
        {"x": [0, 3, 5, 9], "tr": 20},
        {"x": [3, 5, 9]},
    ],
    ids=["found failed", "a window that ends", "no zeros"],
)
def test_zeros_that_do_not_split_off(rows):
    data = sp.SurpyvalData(**rows)
    assert direct_shape.solve_with_zeros(sp.Weibull, data) is None


def test_a_stretch_is_the_same_by_the_series_and_the_closed_form():
    """``_stretches`` changes from the one to the other at 1."""
    v = np.array([1.0 - 1e-9, 1.0 + 1e-9])
    for each in direct_shape._stretches(v):
        assert each[0] == pytest.approx(each[1], rel=1e-8)
    tiny = direct_shape._stretches(np.array([1e-12]))
    np.testing.assert_allclose(
        [each[0] for each in tiny],
        [1e-12 ** (k + 1) / (k + 1) for k in range(4)],
        rtol=1e-11,
    )


def test_a_regression_starts_from_a_searched_fit(monkeypatch):
    """Where a coefficient runs off, the last digits of the start decide
    where the search stops: a start that is off by 1e-12 of itself turned
    "no finite maximum" into "unverified"."""
    x, c = np.array([0.5, 1.0, 0.5, 1.0]), np.array([0, 0, 1, 0])
    data = sp.SurpyvalData(x, c)
    started = baseline_start(sp.Weibull, data, True)
    assert started.optimizer != "direct"
    assert sp.Weibull.fit(x, c=c).optimizer == "direct"
    monkeypatch.setattr(mle_module, "_without_a_search", lambda _: None)
    np.testing.assert_array_equal(
        started.params, sp.Weibull.fit(x, c=c).params
    )


@pytest.mark.parametrize(
    "family, options, theorems",
    [
        ("Weibull", {}, None),
        ("GumbelLEV", {"c": [0, -1, 0, 0, 0]}, None),
        ("Weibull", {"tl": 1}, "Theorems 1 and 2"),
        ("Gumbel", {"tl": [0, 3, 3, 0, 3]}, "Theorems 1 and 2"),
        ("GumbelLEV", {"tr": 30}, "Theorems 1 and 2"),
        ("Gompertz", {}, "Theorems 2 and 6"),
        ("Gompertz", {"tl": 1}, "Theorems 2 and 6"),
        (
            "Weibull",
            {"zi": True, "tl": [0, 3, 3, 0, 3, -1]},
            "Theorems 1, 2 and 7",
        ),
        ("Weibull", {"zi": True}, "Theorem 7"),
        ("Gompertz", {"zi": True}, "Theorems 2, 6 and 7"),
    ],
)
def test_a_direct_fit_names_the_theorems_that_it_rests_on(
    family, options, theorems
):
    x = [4, 7, 9, 12, 15] + [0] * bool(options.get("zi"))
    model = getattr(sp, family).fit(x, **options)
    assert model.optimizer == "direct" and model.maximum == "verified"
    # (the shape by the one equation where nobody entered late, and by that of
    # late entry; the zeros split off by a theorem of the second page)
    names = []
    if theorems in (None, "Theorem 7"):
        names.append("proofs/weibull_one_way: Theorem 4")
    if theorems is not None:
        names.append(f"proofs/weibull_direct_late: {theorems}")
    assert model.maximum_check().theorem == "; ".join(names)


# ---------------------------------------------------------------------------
# What only a search has a use for
# ---------------------------------------------------------------------------
@pytest.fixture
def plain_fit():
    return sp.Weibull.fit([3, 5, 8, 9, 14], [0, 0, 0, 1, 0])


def _with_a_start(monkeypatch):
    """The same fit, with its start worked out first."""
    with monkeypatch.context() as patch:
        patch.setattr(optimised_fit, "mle_without_a_start", lambda *a: None)
        return sp.Weibull.fit([3, 5, 8, 9, 14], [0, 0, 0, 1, 0])


def _same_scale(one, other):
    assert list(one) == list(other)
    np.testing.assert_array_equal(one["init"], other["init"])
    at = np.array([-0.3, 0.7])
    for name in ("transform", "inv_trans", "const"):
        there = np.exp(at) if name == "transform" else at
        np.testing.assert_array_equal(one[name](there), other[name](there))
    assert one["fixed_idx"] == other["fixed_idx"] == []


def test_no_start_is_worked_out_for_a_direct_solution(monkeypatch):
    def refused(*args, **kwargs):
        raise AssertionError("a start was worked out")

    monkeypatch.setattr(type(sp.Weibull), "_initial_guess", refused)
    model = sp.Weibull.fit([3, 5, 8, 9, 14], [0, 0, 0, 1, 0])
    assert model.optimizer == "direct" and model.aic() > 0
    with pytest.raises(AssertionError, match="a start was"):
        model.fitting_info


@pytest.mark.parametrize("first", ["fitting_info", "res"])
def test_the_start_is_there_when_it_is_asked_for(
    first, plain_fit, monkeypatch
):
    known = _with_a_start(monkeypatch)
    assert "_later" not in vars(known) and "_later" in vars(plain_fit)
    assert hasattr(plain_fit, first)
    assert vars(plain_fit).keys() == vars(known).keys()
    _same_scale(plain_fit.fitting_info, known.fitting_info)
    assert plain_fit.fitting_info is plain_fit.fitting_info
    np.testing.assert_array_equal(plain_fit.res.pop("x"), known.res.pop("x"))
    assert plain_fit.res == known.res


@pytest.mark.parametrize(
    "again",
    [copy.copy, copy.deepcopy, lambda m: pickle.loads(pickle.dumps(m))],
)
def test_a_copy_holds_what_was_not_asked_for(again, plain_fit, monkeypatch):
    known = _with_a_start(monkeypatch)
    model = again(plain_fit)
    assert vars(model).keys() == vars(known).keys()
    _same_scale(model.fitting_info, known.fitting_info)
    np.testing.assert_array_equal(model.res.x, known.res.x)


def test_one_set_by_hand_is_kept(plain_fit):
    plain_fit.res = "mine"
    assert plain_fit.fitting_info["init"].shape == (2,)
    assert plain_fit.res == "mine"


def test_only_what_was_left_is_written(plain_fit):
    """All the attributes were written back, over any that another thread
    had set since they were read."""
    written = set()

    class Attributes(dict):
        def update(self, *args, **kwargs):
            written.update(dict(*args, **kwargs))
            super().update(*args, **kwargs)

        def setdefault(self, name, value=None):
            if name not in self:
                written.add(name)
            return super().setdefault(name, value)

        def __setitem__(self, name, value):
            written.add(name)
            super().__setitem__(name, value)

    held = Attributes(vars(plain_fit), res="of the other thread")

    class StandIn:
        __dict__ = property(lambda self: held)
        _later = plain_fit._later

    type(plain_fit)._work_out_the_rest(StandIn())
    assert written == {"fitting_info"}
    assert held["res"] == "of the other thread" and "_later" not in held


def test_a_parameter_said_to_be_held_on_a_fresh_fit_is(plain_fit):
    free = plain_fit.aic()
    plain_fit.fitting_info = {"fixed_idx": [1]}
    assert plain_fit._user_fixed_idx() == {1}
    # (one parameter fewer is counted)
    plain_fit.__dict__.pop("_aic", None)
    assert plain_fit.aic() == pytest.approx(free - 2)


def test_a_model_without_a_fit_has_neither():
    model = sp.Weibull.from_params([10, 2])
    for name in ("fitting_info", "res"):
        assert not hasattr(model, name)
        with pytest.raises(AttributeError, match=f"no attribute '{name}'"):
            getattr(model, name)
