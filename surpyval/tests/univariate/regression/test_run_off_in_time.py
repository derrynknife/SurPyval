"""A run-off without an exact failure is refused in good time."""

import autograd.numpy as anp
import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.parametric import _rate_across
from surpyval.univariate.parametric.fitters.runaway import _flat_outwards
from surpyval.univariate.regression import _fit_skeleton, _regression_fitter

# Units seen running or found failed, each with an entry and an end of its own
X = [
    6.6957622243193295,
    8.666133483699294,
    7.106966768507055,
    3.5938965592415326,
    23.577953360144722,
    14.52348204181409,
    8.01928408725652,
    8.46959013786464,
    19.266274134105654,
    8.050498708161163,
    11.754683147661341,
    2.4247054176951193,
    1.0832614297933267,
    19.056685260814135,
    14.48955769508252,
    10.896031678699943,
    13.777286304951454,
    18.26336408048144,
    3.881585893082051,
    14.342385866632695,
    7.144598582600355,
    5.9664236635884675,
    12.021314023614215,
    10.852530706051976,
]
C = [1, -1, -1, -1] * 6
TL = [
    0.5,
    0.7000000000000001,
    0.6000000000000001,
    0.2,
    2.2,
    1.3,
    0.7000000000000001,
    0.7000000000000001,
    1.8,
    0.7000000000000001,
    1.0,
    0.1,
    0.05,
    1.8,
    1.3,
    0.9,
    1.2000000000000002,
    1.7000000000000002,
    0.2,
    1.3,
    0.6000000000000001,
    0.4,
    1.1,
    0.9,
]
TR = [
    12.66744280901351,
    21.249991025538197,
    12.795138357782662,
    13.481118472402269,
    38.120365790349666,
    21.47809529942152,
    17.49845150708233,
    26.718374777158004,
    51.90404523954482,
    18.744972763860645,
    27.151030203678996,
    8.528717075941213,
    5.279799523759683,
    26.429425179940925,
    32.58165677684444,
    26.64869375615527,
    29.444082102917015,
    38.67596566912955,
    10.619950427711085,
    24.545524337068805,
    15.411685943807633,
    15.61249066545653,
    36.583063189657985,
    27.545551396381477,
]
Z = [
    -1.3848575093169595,
    0.03722582237919925,
    1.8626161165913222,
    -0.9928809603639671,
    0.34327962389939015,
    0.5169661043184514,
    2.8553855371856356,
    -2.1419699994797767,
    0.546879271955271,
    0.09150608725508909,
    0.6028082706840573,
    0.5599987155355269,
    -1.0571788290125046,
    -0.22714252934218337,
    0.39672907184126316,
    0.36212090624143256,
    -1.631932792965937,
    -1.1594048682140776,
    0.09878651661707018,
    1.0485820630828722,
    0.44313567618163974,
    -2.10033543426677,
    1.3089934450034375,
    -1.1146902187450933,
]


def test_a_run_off_without_a_failure_takes_few_looks(monkeypatch):
    """It took 4,794 looks at the likelihood, and 105 seconds: Nelder-Mead
    went on around a point where the log-likelihood is infinite. (Which of two
    refusals it is hangs on the last digits of the data.)"""
    looks = []
    whole = _regression_fitter.regression_neg_ll

    def counted(*args, **kwargs):
        looks.append(1)
        return whole(*args, **kwargs)

    monkeypatch.setattr(_regression_fitter, "regression_neg_ll", counted)
    with pytest.raises(
        ValueError, match="(?i)finite maximum|verified maximum"
    ):
        sp.WeibullPH.fit(X, Z=np.array(Z)[:, None], c=C, tl=TL, tr=TR)
    assert 0 < len(looks) < 1500


def test_a_search_without_slopes_ends_at_an_infinite_likelihood():
    looks = []

    def endless(x):
        looks.append(1)
        return -np.inf if x[0] > 5 else -x[0]

    found = _fit_skeleton.without_slopes(endless, np.array([1.0]))
    assert found.fun == -np.inf and found.x[0] > 5 and not found.success
    assert len(looks) < 20


def test_and_is_nelder_meads_elsewhere():
    def bowl(x):
        return (x[0] - 3) ** 2 + (x[1] + 1) ** 4

    start = np.array([0.5, 0.5])
    found = _fit_skeleton.without_slopes(bowl, start)
    known = minimize(
        bowl, start, method="Nelder-Mead", options={"maxiter": 1000}
    )
    np.testing.assert_array_equal(found.x, known.x)


def pieces(rate, low, high, by_log=False):
    return _rate_across.pieces_across(
        np.array([low]), np.array([high]), np.array([0]), rate, by_log
    )


@pytest.mark.parametrize("fall", [0.1, 5.0, 300.0, 1e5])
def test_the_pieces_add_up_to_the_window(fall):
    parts, values, valid = pieces(lambda x, _: np.exp(-fall * x), 1e-3, 2.0)
    known = np.exp(-fall * 1e-3) * -np.expm1(-fall * (2.0 - 1e-3)) / fall
    np.testing.assert_allclose(values.sum(), known, rtol=1e-11)
    assert valid.all() and len(values) < 60


@pytest.mark.parametrize("shape", [0.1, 0.5, 1.3, 2.5])
def test_and_to_one_from_age_0(shape, monkeypatch):
    """A Weibull's hazard there is a power of the age: each halving takes off
    a steady share, which is no rounding, and is followed as far as without
    the rule for that."""

    def rate(x, _):
        return shape * x ** (shape - 1)

    _, values, _ = pieces(rate, 0.0, 1e-6)
    monkeypatch.setattr(_rate_across, "_ROUNDING", 0.0)
    _, whole, _ = pieces(rate, 0.0, 1e-6)
    np.testing.assert_allclose(values.sum(), whole.sum(), rtol=1e-12)
    if shape > 1:
        np.testing.assert_allclose(values.sum(), 1e-6**shape, rtol=1e-11)


@pytest.mark.parametrize("power", [-0.5, 0.3, 0.8])
def test_nor_to_one_inside_of_the_window(power, monkeypatch):
    def rate(x, _):
        return np.abs(x - 0.7) ** power

    _, values, _ = pieces(rate, 0.0, 2.0)
    monkeypatch.setattr(_rate_across, "_ROUNDING", 0.0)
    _, whole, _ = pieces(rate, 0.0, 2.0)
    np.testing.assert_allclose(values.sum(), whole.sum(), rtol=1e-12)


def test_nor_to_the_start_of_a_life_inside_of_the_window(monkeypatch):
    """A margin of a copula with an offset and units that failed at 0."""

    def rate(x, _):
        return 1.3 * np.maximum(x - 2.5, 0.0) ** 0.3

    _, values, _ = pieces(rate, 2.2, 2.6)
    monkeypatch.setattr(_rate_across, "_ROUNDING", 0.0)
    _, whole, _ = pieces(rate, 2.2, 2.6)
    np.testing.assert_allclose(values.sum(), whole.sum(), rtol=1e-12)
    np.testing.assert_allclose(values.sum(), 0.1**1.3, rtol=1e-9)


def test_a_window_is_not_cut_for_the_rounding_of_its_rate(monkeypatch):
    def cut():
        noise = np.random.default_rng(1)

        def rate(x, _):
            return np.exp(-x) * (1 + 1e-9 * noise.normal(size=x.shape))

        return pieces(rate, 0.0, 3.0)[1]

    values = cut()
    np.testing.assert_allclose(values.sum(), -np.expm1(-3.0), rtol=1e-8)
    monkeypatch.setattr(_rate_across, "_ROUNDING", 0.0)
    whole = cut()
    assert len(whole) > 100 and 4 * len(values) < len(whole)


def test_a_rate_takes_one_call_for_a_window_it_is_smooth_in():
    calls = []

    def rate(x, _):
        calls.append(1)
        return 1 + x

    pieces(rate, 0.0, 1.0)
    assert len(calls) == 1


@pytest.mark.parametrize(
    "neg_ll, runs_off",
    [
        # (one unit is 6 of x: e^-34 beside e^-40 is above the rounding of
        # so small a likelihood's 1, and e^-46 is not)
        (lambda x: 30 * anp.exp(-x[0]) + (x[1] - x[0]) ** 2, True),
        (lambda x: 1e-9 * (x[0] - 40) ** 2 + (x[1] - x[0]) ** 2, False),
        (lambda x: 0.0 * x[0] + (x[1] - x[0]) ** 2, False),
    ],
)
def test_whether_a_profile_is_flat_outwards(neg_ll, runs_off):
    at = np.array([40.0, 40.0])
    assert _flat_outwards(neg_ll, at, 0, np.array([6.0, 6.0])) is runs_off
