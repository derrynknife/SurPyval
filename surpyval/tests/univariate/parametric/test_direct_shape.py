"""The Weibull fit without a search (``fitters.direct_shape``), against
arithmetic of many digits, the search, and the steps that go one way to the
same shape, whose theorems (``docs/proofs/weibull_one_way.rst``) are held
here too."""

import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.distributions.weibull import Weibull_
from surpyval.univariate.parametric.fitters import mle as mle_module
from surpyval.univariate.parametric.fitters import direct_shape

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
    return tuple(float(each[0]) for each in found if each is not found.centre)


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
        b, _, gap, asked = (float(each[0]) for each in found)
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
        b, centre, gap, looks = (float(each[0]) for each in found)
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
        {"tl": 1.0},
        {"tr": 40.0},
        {"c": [0, 0, -1, 0, 0]},
        {"offset": True},
        {"lfp": True},
        {"fixed": {"beta": 2.0}},
        {"how": "MPS"},
        {"hr": 2.0},
    ],
    ids=lambda options: next(iter(options)),
)
def test_other_fits_are_searched_for(options):
    model = sp.Weibull.fit([3.0, 5.0, 8.0, 9.0, 12.0], **options)
    assert model.optimizer != "direct"


def test_a_law_of_the_users_own_is_searched_for(monkeypatch):
    class Mine(Weibull_):
        pass

    x = [3.0, 5.0, 8.0, 9.0, 12.0]
    assert Mine("Mine").fit(x).optimizer != "direct"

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
