"""The predictions of a Bayesian regression ask the family's function for many
draws in one call (``bayes._draws_together``). They are the numbers of the
loop over the draws that this replaced, to the last bit, for every regression
that ``fit_bayes`` takes: that loop is written out here (``_one_by_one``)."""

import functools
import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import life_models
from surpyval.bayes import _draws_together
from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted
from surpyval.univariate.regression import _log_age

LAWS = sorted(_draws_together.LAWS)
FUNCTIONS = ("sf", "ff", "df", "hf")
#: The laws an accelerated life model and a distributional regression take
LIFE_LAWS = [
    "Exponential",
    "Gumbel",
    "LogNormal",
    "Normal",
    "Weibull",
]
LIVES = [
    "Arrhenius",
    "DualExponential",
    "DualPower",
    "Eyring",
    "GeneralLinear",
    "GeneralLogLinear",
    "InverseExponential",
    "InverseEyring",
    "InversePower",
    "Linear",
    "Power",
    "PowerExponential",
]


def _one_by_one(fitter, name, x, Z, draws):
    with np.errstate(all="ignore"):
        return np.stack(
            [
                np.asarray(getattr(fitter, name)(x, Z, *d), dtype=float)
                for d in draws
            ]
        )


def _baseline(dist, size, rng):
    """Draws of a law's parameters: near one another, apart, and (a few) far
    out of what a fit has, where some laws turn to their logs."""
    columns = []
    for low, high in dist.bounds:
        spread = rng.choice([0.2, 1.0, 3.0], size)
        v = rng.normal(0.7, spread)
        if low is not None and high is not None:
            v = low + (high - low) / (1 + np.exp(-v))
        elif low is not None:
            v = low + np.exp(v)
            v[rng.random(size) < 0.06] = rng.choice([1e-200, 1e-40, 1e200])
            # (powers numpy has a way of its own for)
            v[rng.random(size) < 0.06] = rng.choice([0.5, 1.5, 2.0, 3.0])
        else:
            v[rng.random(size) < 0.06] = rng.choice([0.0, -1e200, 1e35])
        columns.append(v)
    return columns


def _times(law, inner):
    """Ages in the middle and in both tails; without ``inner`` with 0 and
    infinity too, and for a law of any age with some below 0."""
    x = np.r_[1e-300, 1e-80, 1e-12, 0.01, 0.7, 3.3, 9.0, 40.0, 1e3, 1e80]
    if inner:
        return x[2:-1]
    x = np.r_[0.0, x, 1e300, np.inf]
    if not np.isfinite(law.support[0]):
        x = np.r_[-np.inf, -1e3, -3.0, x]
    return x


def _same(fitter, draws, law, rows, rng):
    """Every function, over times and rows of each shape, beside the loop."""
    for inner in (True, False):
        x = _times(law, inner)
        many = rows(x.size)
        for at, Z in (
            (x, many),
            (x, many[:1]),
            (x[3:4], many),
            (x[3:4], many[:1]),
            (x, 2010.0 + many),
        ):
            for name in FUNCTIONS:
                want = _one_by_one(fitter, name, at, Z, draws)
                with np.errstate(all="ignore"):
                    got = _draws_together.values(fitter, name, at, Z, draws)
                assert got.shape == want.shape and got.dtype == want.dtype
                np.testing.assert_array_equal(got, want, err_msg=name)


@pytest.mark.parametrize("kind", ["PH", "AFT", "PO", "AH"])
@pytest.mark.parametrize("name", LAWS)
def test_the_linear_regressions(kind, name):
    law = getattr(sp, name)
    fitter = getattr(sp, kind)(law)
    assert _draws_together._linear(fitter) and _draws_together._ours(fitter)
    rng = np.random.default_rng(LAWS.index(name))
    for q in (1, 3):
        coefs = rng.normal(0, rng.choice([0.1, 1.0, 30.0], (40, 1)), (40, q))
        draws = np.column_stack([*_baseline(fitter.dist, 40, rng), coefs])
        _same(fitter, draws, law, lambda n: rng.normal(size=(n, q)), rng)


@pytest.mark.parametrize("kind", ["PH", "AFT", "PO", "AH"])
@pytest.mark.parametrize("name", LAWS)
def test_a_parameter_that_is_held(kind, name):
    # numpy squares x for x**2.0, but takes the power for x**[2.0, 2.0]
    law = getattr(sp, name)
    fitter = getattr(sp, kind)(law)
    rng = np.random.default_rng([11, LAWS.index(name)])
    k = len(fitter.dist.bounds)
    x = np.r_[0.0, rng.uniform(0, 1, 40), rng.uniform(1, 30, 40), np.inf]
    Z = rng.normal(size=(x.size, 1))
    for i in range(k):
        for value in (0.5, 0.7, 1.0, 1.5, 2.0, 3.0):
            draws = np.column_stack(
                [rng.uniform(0.5, 4.0, (30, k)), rng.normal(0, 0.5, 30)]
            )
            draws[:, i] = value
            for f in FUNCTIONS:
                want = _one_by_one(fitter, f, x, Z, draws)
                with np.errstate(all="ignore"):
                    got = _draws_together.values(fitter, f, x, Z, draws)
                np.testing.assert_array_equal(got, want, err_msg=f)


@pytest.mark.parametrize("life", LIVES)
@pytest.mark.parametrize("name", LIFE_LAWS)
def test_the_accelerated_life_models(life, name):
    law, life = getattr(sp, name), getattr(life_models, life)
    fitter = sp.AcceleratedLife(law, life)
    assert _draws_together._by_rows(fitter) and _draws_together._ours(fitter)
    rng = np.random.default_rng(1)
    q = getattr(life, "n_stresses", 1) or 2

    def rows(n):
        return rng.uniform(1.5, 4.0, (n, q))

    # (a general one has a constant and a coefficient a stress, which it
    # names when it is fitted)
    general = life in (life_models.GeneralLinear, life_models.GeneralLogLinear)
    size = q + 1 if general else len(life.phi_param_map)
    coefs = rng.normal(0.6, 0.4, (40, size))
    draws = np.column_stack([*_baseline(fitter.dist, 40, rng), coefs])
    _same(fitter, draws, law, rows, rng)


@functools.cache
def _distributional(name):
    """A fitter that has seen data (and so which columns are whose)."""
    rng = np.random.default_rng(2)
    law = getattr(sp, name)
    Z = rng.normal(size=(30, 2))
    x = rng.uniform(0.1, 0.9, 30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.Distributional(law).fit(x, Z).model


@pytest.mark.parametrize("name", LAWS)
def test_the_distributional_regressions(name):
    try:
        fitter = _distributional(name)
    except (ValueError, NotImplementedError) as refused:
        pytest.skip(f"{name}: {refused}")
    assert _draws_together._by_rows(fitter) and _draws_together._ours(fitter)
    rng = np.random.default_rng(3)
    k = len(fitter.dist.bounds)
    coefs = rng.normal(0, rng.choice([0.1, 1.0, 9.0], (40, 1)), (40, 2 * k))
    draws = np.column_stack([*_baseline(fitter.dist, 40, rng), coefs])
    law = getattr(sp, name)
    _same(fitter, draws, law, lambda n: rng.normal(size=(n, 2)), rng)


CURED = [
    "WeibullZeroInflated[bayes]",
    "WeibullPromotionTimeCure[bayes]",
    "WeibullMixtureCure[bayes]",
]


@pytest.mark.parametrize("name", CURED)
def test_the_units_that_never_fail_or_fail_at_0(name):
    case = CASE_BY_NAME[name]
    model = fitted(case)
    fitter, own = model.model, model._draws()[:60]
    assert _draws_together._by_rows(fitter) and _draws_together._ours(fitter)
    rng = np.random.default_rng(4)
    wide = own + rng.normal(0, 3.0, own.shape) * (rng.random(own.shape) < 0.1)
    low = [b is not None and b == 0 for b, _ in fitter.dist.bounds]
    top = [b is not None for _, b in fitter.dist.bounds]
    for i, (at_0, at_1) in enumerate(zip(low, top)):
        if at_0:
            wide[:, i] = np.abs(wide[:, i])
        if at_1:
            wide[:, i] = np.clip(wide[:, i], 0.0, 1.0)
    q = np.shape(case.Z)[1]
    for draws in (own, wide):
        _same(
            fitter, draws, sp.Weibull, lambda n: rng.normal(size=(n, q)), rng
        )


# -- how many calls, and in what blocks --------------------------------------


def _weibull_draws(size):
    rng = np.random.default_rng(5)
    return np.column_stack(
        [
            rng.uniform(5, 9, size),
            rng.uniform(1, 2, size),
            rng.normal(0, 0.3, size),
        ]
    )


def test_ordinary_draws_are_asked_together_and_the_others_alone(monkeypatch):
    draws = _weibull_draws(50)
    draws[[7, 30], 0] = 1e160, 1e-160  # scales with no square
    draws[20, 2] = 400.0  # exp(beta'Z) at 1e173
    x, Z = np.array([1.0, 2.0, 3.0]), np.ones((1, 1))
    asked, own = [], sp.WeibullPH.__class__.sf

    def counting(self, x, *rest):
        asked.append(np.size(x))
        return own(self, x, *rest)

    monkeypatch.setattr(sp.WeibullPH.__class__, "sf", counting)
    with np.errstate(all="ignore"):
        _draws_together.values(sp.WeibullPH, "sf", x, Z, draws)
    # the first draw (whose shape is every draw's), 46 together, three alone
    assert sorted(asked) == [3, 3, 3, 3, 46 * 3]


@pytest.mark.parametrize("at_once", [1, 299, 300, 301, 900, 10**9])
def test_the_blocks_do_not_show(monkeypatch, at_once):
    draws = _weibull_draws(41)
    draws[11, 0] = 1e160
    x, Z = np.linspace(0.0, 30.0, 100), np.array([0.7])
    want = _one_by_one(sp.WeibullPH, "df", x, Z, draws)
    monkeypatch.setattr(_draws_together, "_AT_ONCE", at_once)
    monkeypatch.setattr(_draws_together, "_FEWEST", 0)
    got = _draws_together.values(sp.WeibullPH, "df", x, Z, draws)
    np.testing.assert_array_equal(got, want)


# -- what is left to one draw a call -----------------------------------------


class _Mine(type(sp.Weibull)):  # type: ignore[misc]
    """A law of the user's own under SurPyval's name."""


class _MyPH(type(sp.WeibullPH)):  # type: ignore[misc]
    """A regression of the user's own."""


def _with_its_own(name):
    """A PH whose function ``name`` the user has written for one draw."""
    fitter = sp.PH(sp.Weibull)

    def mine(x, alpha, beta):
        return (np.asarray(x) / np.ravel(alpha)[0]) ** np.ravel(beta)[0]

    setattr(fitter, name, mine)
    return fitter


def test_a_function_set_on_the_fitter_keeps_one_draw_a_call():
    fitter = sp.PH(sp.Weibull)
    fitter.sf = lambda x, Z, alpha, *_: np.exp(-np.asarray(x) / float(alpha))
    draws, x = _weibull_draws(30), np.array([1.0, 2.0, 3.0])
    got = _draws_together.values(fitter, "sf", x, np.ones((1, 1)), draws)
    np.testing.assert_array_equal(got, np.exp(-x / draws[:, [0]]))


def test_a_function_set_on_the_law_keeps_one_draw_a_call():
    law = type(sp.Weibull)("Weibull")
    assert _draws_together._ours(sp.PH(law))
    law.Hf = lambda x, alpha, beta: np.asarray(x) / float(alpha)
    draws, x = _weibull_draws(30), np.array([1.0, 2.0, 3.0])
    draws[:, 2] = 0.0
    fitter = sp.PH(law)
    got = _draws_together.values(fitter, "Hf", x, np.ones((1, 1)), draws)
    np.testing.assert_array_equal(got, x / draws[:, [0]])


@pytest.mark.parametrize("times, calls", [(4000, 5), (4001, 100)])
def test_many_times_keep_one_draw_a_call(times, calls, monkeypatch):
    draws, Z = _weibull_draws(100), np.ones((1, 1))
    x = np.linspace(0.0, 30.0, times)
    want = _one_by_one(sp.WeibullPH, "sf", x, Z, draws)
    asked, own = [], type(sp.WeibullPH).sf

    def counting(self, x, *rest):
        asked.append(np.size(x))
        return own(self, x, *rest)

    monkeypatch.setattr(type(sp.WeibullPH), "sf", counting)
    got = _draws_together.values(sp.WeibullPH, "sf", x, Z, draws)
    assert len(asked) == calls
    np.testing.assert_array_equal(got, want)


OTHERS = [
    "BirnbaumSaunders",
    "Gamma",
    "GeneralizedF",
    "GeneralizedGamma",
    "InverseGaussian",
]


@pytest.mark.parametrize(
    "make",
    [
        lambda: sp.PH(_Mine("Weibull")),
        lambda: _MyPH("WeibullPH", sp.Weibull, *_phi_of(sp.WeibullPH)),
        lambda: type(sp.WeibullPH)(
            "WeibullPH",
            sp.Weibull,
            lambda Z, *params: (1 + Z @ np.array(params)) ** 2,
            *_phi_of(sp.WeibullPH)[1:],
        ),
        lambda: _with_its_own("Hf_dist"),
        *(lambda name=name: sp.PH(getattr(sp, name)) for name in OTHERS),
    ],
    ids=["a law", "a regression", "a multiplier", "a hazard", *OTHERS],
)
def test_what_is_not_shown_keeps_one_draw_a_call(make, monkeypatch):
    fitter = make()
    k = len(fitter.dist.bounds)
    draws = np.full((6, k + 1), 0.7) + 0.01 * np.arange(6)[:, None]
    x, Z = np.array([1.0, 2.0, 3.0]), np.ones((1, 1))
    asked, own = [], type(fitter).sf

    def counting(self, x, *rest):
        asked.append(np.size(x))
        return own(self, x, *rest)

    monkeypatch.setattr(type(fitter), "sf", counting)
    got = _draws_together.values(fitter, "sf", x, Z, draws)
    assert asked == [3] * 6
    np.testing.assert_array_equal(got, _one_by_one(fitter, "sf", x, Z, draws))


def _phi_of(fitter):
    return (
        fitter.phi,
        fitter.phi_name,
        fitter.phi_bounds,
        fitter.phi_param_map,
        fitter.phi_init,
    )


# -- the model's own functions -----------------------------------------------

MODELS = [
    "WeibullPH[bayes]",
    "WeibullPO[bayes]",
    "ExponentialAH[bayes]",
    "WeibullDistributional[bayes]",
    *CURED,
]


def _answers(model, x, Z):
    # (a zero-inflated model has no survival's quantile at every p)
    def ask(f, *args, **kwargs):
        with warnings.catch_warnings(record=True) as told:
            warnings.simplefilter("always")
            try:
                out = np.asarray(f(*args, **kwargs))
            except (ValueError, NotImplementedError) as refused:
                return str(refused), []
        return out, [(w.category, str(w.message)) for w in told]

    out = {}
    for name in ("sf", "ff", "df", "hf", "Hf"):
        out[name] = ask(getattr(model, name), x, Z)
        out[f"{name} grid"] = ask(getattr(model, name), x, Z, grid=True)
        out[f"{name} cri"] = ask(model.cri, x, Z, on=name)
    out["qf"] = ask(model.qf, np.full(len(x), 0.3), Z)
    return out


def _assert_same_answers(got, want):
    assert got.keys() == want.keys()
    for key in want:
        assert got[key][1] == want[key][1], key
        if isinstance(want[key][0], str):
            assert got[key][0] == want[key][0]
            continue
        assert got[key][0].dtype == want[key][0].dtype
        np.testing.assert_array_equal(got[key][0], want[key][0], err_msg=key)


@pytest.mark.parametrize("name", MODELS)
def test_a_models_predictions(name, monkeypatch):
    case = CASE_BY_NAME[name]
    model = fitted(case)
    x = np.array([-1.0, 0.0, 0.3, 2.0, 9.0, 60.0, 1e4, np.inf])
    Z = np.resize(np.asarray(case.Z, dtype=float), (x.size, case.Z.shape[1]))
    got = _answers(model, x, Z)
    monkeypatch.setattr(_draws_together, "LAWS", frozenset())
    _assert_same_answers(got, _answers(model, x, Z))


def test_weighted_draws_and_a_covariate_far_from_0(monkeypatch):
    rng = np.random.default_rng(6)
    Z = np.c_[rng.normal(2010.0, 4.0, 30), rng.integers(0, 2, 30)]
    x = 10 * rng.weibull(1.5, 30) * np.exp(0.05 * (Z[:, 0] - 2010))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.WeibullAFT.fit_bayes(x, Z, importance=True)
    at, rows = np.array([0.5, 5.0, 40.0]), Z[:3]
    got = _answers(model, at, rows)
    monkeypatch.setattr(_draws_together, "LAWS", frozenset())
    _assert_same_answers(got, _answers(model, at, rows))


@pytest.mark.parametrize("beta, calls", [(1.7, 2), (2.0, 1024)])
def test_a_shape_that_is_held_in_the_fit(beta, calls, monkeypatch):
    rng = np.random.default_rng(12)
    Z = rng.normal(size=(30, 1))
    x = 10 * rng.weibull(2.0, 30) * np.exp(-0.3 * Z[:, 0])
    model = sp.WeibullPH.fit_bayes(x, Z, fixed={"beta": beta})
    at, rows = np.linspace(0.1, 30.0, 20), np.resize(Z, (20, 1))
    asked, own = [], type(sp.WeibullPH).sf

    def counting(self, x, *rest):
        asked.append(np.size(x))
        return own(self, x, *rest)

    monkeypatch.setattr(type(sp.WeibullPH), "sf", counting)
    model.sf(at, rows)
    assert len(asked) == calls
    got = _answers(model, at, rows)
    monkeypatch.setattr(_draws_together, "LAWS", frozenset())
    _assert_same_answers(got, _answers(model, at, rows))


@pytest.mark.parametrize("beta", [0.5, 1.5, 1.7, 2.0, 3.0])
def test_a_shape_that_is_held_at_one_row_of_covariates(beta, monkeypatch):
    # (whose parameters are arrays of one number)
    rng = np.random.default_rng(13)
    Z = rng.normal(size=(30, 1))
    x = 10 * rng.weibull(2.0, 30) * np.exp(0.3 * Z[:, 0])
    model = sp.Distributional(sp.Weibull).fit_bayes(
        x, Z, fixed={"beta": beta}, covariates={"alpha": [0]}
    )
    at = np.linspace(0.1, 30.0, 200)
    got = [model._per_draw(name)(at, Z[:1]) for name in FUNCTIONS]
    monkeypatch.setattr(_draws_together, "LAWS", frozenset())
    want = [model._per_draw(name)(at, Z[:1]) for name in FUNCTIONS]
    np.testing.assert_array_equal(got, want)


def test_the_range_together_is_within_every_laws_own():
    # (a draw past these turns a law to its logs for the whole call)
    assert _draws_together._LARGE < _log_age._FAR
