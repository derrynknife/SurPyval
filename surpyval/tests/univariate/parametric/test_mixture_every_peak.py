"""``MixtureModel.fit(..., solve=True)``: every peak of a mixture's likelihood
that a search finds, and which of them is the fit."""

import json
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize

import surpyval as surv
from surpyval.univariate.parametric import _mixture_search as searching
from surpyval.utils.errors import NotAvailable
from surpyval.utils.surpyval_data import SurpyvalData

#: Thirteen failures on which the usual fit ends 3.3 below another peak
AGES = [11, 12, 14, 15, 19, 70, 73, 96, 136, 166, 182, 187, 195]


@pytest.fixture(scope="module")
def solved():
    return surv.MixtureModel.fit(AGES, dist=surv.Weibull, m=2, solve=True)


def _kinds():
    """Data of every kind, from one mixture."""
    rng = np.random.default_rng(20270102)
    n = 40
    early = rng.random(n) < 0.4
    x = np.where(early, 10 * rng.weibull(2, n), 50 * rng.weibull(4, n))
    x = np.round(x + 0.05, 2)
    low = np.round(rng.uniform(0, 5, n), 2)
    late = x > low
    width = np.column_stack([np.floor(x / 4) * 4, np.floor(x / 4) * 4 + 4])
    kept = x < 60
    return {
        "failures": {"x": x},
        "ties": {"x": np.ceil(x / 2) * 2},
        "running": {
            "x": np.minimum(x, 45.0),
            "c": (x > 45).astype(int),
        },
        "found failed": {
            "x": np.where(x < 4, 4.0, x),
            "c": np.where(x < 4, -1, 0),
        },
        "ranges": {
            "x": np.where(early[:, None], width, x[:, None]),
            "c": np.where(early, 2, 0),
        },
        "late entry": {"x": x[late], "tl": low[late]},
        "windows": {"x": x[kept], "tr": np.full(kept.sum(), 60.0)},
    }


KINDS = _kinds()


def _terms(kind, dist=surv.Weibull):
    given = dict(KINDS[kind])
    data = SurpyvalData(
        x=given.pop("x"), c=given.pop("c", None), group_and_sort=True, **given
    )
    return searching.terms_of(dist, data)


def _gradient_and_hessian(f, theta, step=1e-4):
    size = len(theta)
    E = step * np.eye(size)
    up = np.array([f(theta + e) for e in E])
    down = np.array([f(theta - e) for e in E])
    slope = (up - down) / (2 * step)
    bend = np.empty((size, size))
    for i in range(size):
        for j in range(size):
            bend[i, j] = (
                f(theta + E[i] + E[j])
                - f(theta + E[i] - E[j])
                - f(theta - E[i] + E[j])
                + f(theta - E[i] - E[j])
            ) / (4 * step**2)
    return slope, bend


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("dist", [surv.Weibull, surv.LogNormal, surv.Gumbel])
def test_the_climb_has_the_slopes_of_the_likelihood(kind, dist):
    terms = _terms(kind, dist)
    middle = np.average(terms.ages, weights=terms.failed)
    spread = np.std(terms.ages)
    c = middle + spread * np.array([-0.8, 0.5])
    b = np.array([2.1, 1.7]) / spread
    theta = np.array([0.4, *c * b, *np.log(b)])

    def place(theta):
        # (a move of ``z`` is a move of ``c`` by it over ``b``)
        b_new = np.exp(theta[3:])
        moved = (theta[1:3] - c * b) / b
        return np.array([[0.0, theta[0]]]), (c - moved)[None], b_new[None]

    def height(theta):
        return float(searching._at(terms, *place(theta)).value[0])

    here = searching._at(terms, *place(theta))
    slope, bend = _gradient_and_hessian(height, theta)
    # (``z`` and the log of ``b`` do not both stay at the place: the second
    # slopes in ``z`` and ``b`` together have the first one in them)
    size = np.max(np.abs(bend))
    assert here.slope[0] == pytest.approx(slope, abs=1e-5 * size)
    own = -here.minus[0].copy()
    for k in (1, 2):
        own[k, k + 2] += here.slope[0][k]
        own[k + 2, k] += here.slope[0][k]
    assert own == pytest.approx(bend, abs=1e-4 * size)


def test_the_default_is_as_before(solved):
    plain = surv.MixtureModel.fit(AGES, dist=surv.Weibull, m=2)
    assert plain._other_peaks == () and plain._n_optima is None
    assert "Peaks" not in str(plain)
    # (of the example of #2565: EM ends at the third highest)
    assert plain.neg_ll() == pytest.approx(66.6291, abs=1e-3)
    assert solved.neg_ll() == pytest.approx(63.3016, abs=1e-3)
    below = [p.below_best for p in solved.solution.optima]
    assert min(abs(b - 3.3275) for b in below) < 1e-3


def test_every_peak_that_random_climbs_find_is_in_the_list(solved):
    """A hundred climbs by another method from places drawn at random."""
    rng = np.random.default_rng(5)
    x = np.array(AGES, dtype=float)

    def height(theta):
        with np.errstate(all="ignore"):
            p = 1 / (1 + np.exp(-theta[0]))
            a, b = np.exp(theta[1:3]), np.exp(theta[3:])
            z = (x / a[:, None]) ** b[:, None]
            f = b[:, None] / x * z * np.exp(-z)
            return -np.sum(np.log(p * f[0] + (1 - p) * f[1]))

    listed = np.array(
        [solved.neg_ll() + o.below_best for o in solved.solution.optima]
    )
    ends = 0
    for _ in range(100):
        start = [
            rng.normal(),
            *np.log(rng.uniform(10, 200, 2)),
            *rng.uniform(0, 3, 2),
        ]
        end = minimize(height, start, method="BFGS", options={"gtol": 1e-6})
        if not end.success or abs(end.x[0]) > 7:
            continue  # (at one group alone, no peak of two)
        ends += 1
        assert np.min(np.abs(listed - end.fun)) < 1e-4
    assert ends > 20


@pytest.mark.parametrize("kind", KINDS)
def test_each_is_a_peak_of_the_models_own_likelihood(kind):
    model = surv.MixtureModel.fit(
        **KINDS[kind], dist=surv.Weibull, m=2, solve=True
    )
    top = model.neg_ll()
    rng = np.random.default_rng(1)
    for peak in model.solution.optima:
        here = model.neg_ll_of(peak.w, peak.params)
        assert here == pytest.approx(top + peak.below_best, abs=1e-7)
        for _ in range(40):
            by = 1e-3 * rng.normal(size=(2, 3))
            w = peak.w * np.exp(by[:, 0])
            near = peak.params * np.exp(by[:, 1:])
            assert model.neg_ll_of(w / w.sum(), near) > here - 1e-9


@pytest.mark.parametrize(
    "dist",
    [
        surv.LogNormal,
        surv.LogLogistic,
        surv.Normal,
        surv.Logistic,
        surv.Gumbel,
        surv.GumbelLEV,
    ],
    ids=lambda d: d.name,
)
def test_the_quick_families(dist):
    plain = surv.MixtureModel.fit(AGES, dist=dist, m=2)
    model = surv.MixtureModel.fit(AGES, dist=dist, m=2, solve=True)
    assert model._n_optima > 1
    below = [o.below_best for o in model.solution.optima]
    gap = plain.neg_ll() - model.neg_ll()
    # (the usual fit's peak is one of them)
    assert np.min(np.abs(np.array(below) - gap)) < 1e-5


def test_another_family():
    plain = surv.MixtureModel.fit(AGES, dist=surv.Gamma, m=2)
    model = surv.MixtureModel.fit(AGES, dist=surv.Gamma, m=2, solve=True)
    assert model.neg_ll() <= plain.neg_ll() + 1e-6
    assert model._n_optima > 3
    low, high = model.cb(
        100, on="sf", method="bootstrap", n_boot=5, random_state=1
    )
    assert low < high


def test_three_components():
    model = surv.MixtureModel.fit(AGES, dist=surv.Weibull, m=3, solve=True)
    assert model._n_optima > 5
    medians = [
        surv.Weibull.qf(0.5, *row) for row in np.atleast_2d(model.params)
    ]
    assert medians == sorted(medians)


def test_the_fit_is_the_highest_ordinary_peak():
    """Two failures a hair apart make a peak as high as one likes."""
    x = np.sort([*AGES, 96.0005])
    model = surv.MixtureModel.fit(x, dist=surv.Weibull, m=2, solve=True)
    table = model.solution.compare()
    below = table.loc["below_best"].astype(float)
    few = table.loc["fewest_failures"].astype(float)
    assert np.min(below) < -1
    assert few[below.idxmin()] < 2.5
    assert few["fit"] >= 2.5
    assert np.all(below[few >= 2.5] >= 0)
    assert model.maximum == "local maximum"
    assert "higher than the fit" in str(model)


def test_failures_at_one_age_count_once():
    """Nine failures at the age 50 are no spread to fit a group to."""
    x = [5, 9, 14, 22, 30, 37, 50, 61, 75]
    n = [1, 1, 1, 1, 1, 1, 9, 1, 1]
    model = surv.MixtureModel.fit(x, n=n, dist=surv.Weibull, m=2, solve=True)
    for peak in model._other_peaks:
        share = model.with_params(peak.params, w=peak.w)
        narrow = np.argmax(share.params[:, 1])
        if share.params[narrow, 1] > 50:
            assert peak.fewest < 2.5


def test_a_warning_where_no_peak_is_ordinary():
    rng = np.random.default_rng(13)
    x = np.sort(np.round(50 * rng.weibull(2, 7), 1))
    with pytest.warns(UserWarning, match="No peak was found whose groups"):
        surv.MixtureModel.fit(x, dist=surv.Weibull, m=2, solve=True)


class TestPick:
    def test_the_fit(self, solved):
        same = solved.solution.pick("fit")
        assert same is not solved
        assert np.array_equal(same.params, solved.params)

    def test_another(self, solved):
        other = solved.solution.pick(3)
        optimum = solved.solution.optima[2]
        assert np.array_equal(other.params, optimum.params)
        assert np.array_equal(other.w, optimum.w)
        assert other.neg_ll() - solved.neg_ll() == pytest.approx(
            optimum.below_best
        )
        assert other.aic() - solved.aic() == pytest.approx(
            2 * optimum.below_best
        )
        # It has the same peaks, and the first is a peak from it
        assert other.solution.n_optima == solved.solution.n_optima
        assert other.solution.optima[1].below_best == pytest.approx(
            -optimum.below_best
        )
        # Its bounds are its own
        low, high = other.cb(100, on="sf")
        assert low < other.sf(100) < high
        assert low != solved.cb(100, on="sf")[0]

    @pytest.mark.parametrize("name", [0, 1, 99, "best", True, None])
    def test_no_such_peak(self, solved, name):
        with pytest.raises(ValueError, match="name of a column"):
            solved.solution.pick(name)

    def test_a_model_without(self):
        with pytest.raises(NotAvailable, match="as init="):
            surv.Weibull.fit(AGES).solution.pick(2)


class TestKept:
    def _same(self, one, other, scale=1.0):
        a, b = one.solution.compare(), other.solution.compare()
        assert list(a.columns) == list(b.columns)
        rows = ["below_best", "fewest_failures", "w_0", "beta_1"]
        assert a.loc[rows].astype(float).to_numpy() == pytest.approx(
            b.loc[rows].astype(float).to_numpy()
        )
        medians = a.loc["median"].astype(float).to_numpy()
        assert medians / scale == pytest.approx(
            b.loc["median"].astype(float).to_numpy()
        )

    def test_saved(self, solved):
        saved = json.loads(json.dumps(solved.to_dict()))
        self._same(solved, surv.MixtureModel.from_dict(saved))

    def test_another_unit(self, solved):
        self._same(solved, solved.rescale_time(0.5), 0.5)

    def test_a_refit_without_it_drops_them(self):
        model = surv.MixtureModel(dist=surv.Weibull, m=2)
        model.fit(AGES, solve=True)
        model.fit(AGES)
        assert model._other_peaks == () and model._n_optima is None


def test_a_bootstrap_refits_from_the_fits_own_peak(solved):
    from surpyval.univariate.parametric import _mixture_optima

    near = _mixture_optima.refitted(solved, solved.data)
    assert near.params == pytest.approx(solved.params, rel=1e-6)
    low, high = solved.cb(
        100, on="sf", method="bootstrap", n_boot=60, random_state=1
    )
    assert low < solved.sf(100) < high


def test_from_a_data_frame(solved):
    import pandas as pd

    model = surv.MixtureModel(dist=surv.Weibull, m=2).fit_from_df(
        pd.DataFrame({"age": AGES}), x_col="age", solve=True
    )
    assert model.params == pytest.approx(solved.params)


def test_no_warning_of_the_search():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        surv.MixtureModel.fit(AGES, dist=surv.Weibull, m=2, solve=True)
