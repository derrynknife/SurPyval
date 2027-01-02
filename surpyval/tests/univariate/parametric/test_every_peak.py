"""Every peak of a likelihood with one best second parameter at each value of
the first (``fitters/_one_curve``, ``Parametric.other_peaks``, #2390)."""

import json
import warnings

import numpy as np
import pytest

import surpyval as sp

# (it takes names of ``_one_curve`` as it is imported, which a fit does late:
# imported while a test here has one of them replaced, it would keep that)
import surpyval.univariate.parametric._existence  # noqa: F401
from surpyval.univariate.parametric.fitters import _one_curve as oc
from surpyval.utils.no_maximum import NoFiniteMaximumError

mp = pytest.importorskip("mpmath")

inf = np.inf

#: Three peaks (``docs/proofs/counting_peaks.rst``, Theorem 7)
THREE = {
    "x": [[5, 5], [10, 10], [10, 10], [150, 150], [5, 250], [5, 250]]
    + [[5, 5], [10, 10]],
    "c": [-1, -1, -1, -1, 2, 2, 1, 1],
    "n": [2, 20, 4, 60, 12, 7, 65, 30],
    "tl": [0, 0, 0, 0, 0, 2, 2, 2],
    "tr": [600, 30, 600, 600, 600, inf, inf, inf],
}
PEAKS = [
    ((36.23, 0.906), -41.7386),
    ((679.5, 0.1289), -42.4289),
    ((11.236, 4.578), -46.5590),
]


def _built(K, R, N):
    """``K`` peaks (Theorem 8): a chance of 0.9 by the age 100, and windows
    about it, each narrower by ``R``."""
    data = {"x": [100, 100], "c": [-1, 1], "tl": [0, 0], "tr": [inf, inf]}
    data["n"] = [round(0.9 * N), N - round(0.9 * N)]
    for j in range(1, K + 1):
        s = float(R) ** -j
        for c in (-1, 1):
            row = (100, c, 10, 100 * np.exp(-s), 100 * np.exp(9 * s))
            for name, v in zip(("x", "c", "n", "tl", "tr"), row):
                data[name].append(v)
    return data


def _quietly(fit, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit(*args, **kwargs)


def test_three_peaks_are_found_and_told():
    with pytest.warns(UserWarning, match="nearly as well") as said:
        model = sp.Weibull.fit(**THREE)
    assert len(said) == 1
    text = str(said[0].message)
    assert "alpha = 36.23, beta = 0.9058" in text
    assert "alpha = 679.5, beta = 0.1289" in text and "0.69 lower" in text
    # (the third is 4.8 lower, outside the region)
    assert "more" not in text.split("lower")[1].split(".")[0]
    found = [(model.params, -model.neg_ll())]
    found += [(p.params, found[0][1] - p.below) for p in model.other_peaks]
    assert len(found) == 3
    for (params, value), (known, height) in zip(found, PEAKS):
        np.testing.assert_allclose(params, known, rtol=5e-4)
        assert value == pytest.approx(height, abs=1e-4)


@pytest.mark.parametrize(
    "K, R, N, best",
    [(3, 40, 2000, -711.5062), (5, 40, 5000, -1734.4780)]
    + [(7, 20, 9000, -3082.0494)],
)
def test_as_many_peaks_as_were_built(K, R, N, best):
    model = _quietly(sp.Weibull.fit, **_built(K, R, N))
    assert -model.neg_ll() == pytest.approx(best, abs=1e-4)
    assert len(model.other_peaks) == K - 1
    below = [p.below for p in model.other_peaks]
    assert below == sorted(below) and below[0] > 0


@pytest.mark.parametrize("name", ["Normal", "LogNormal", "Gumbel"])
def test_other_laws_have_as_many(name):
    # (on the ages themselves the windows are about 0)
    data = _built(3, 40, 2000)
    if name != "LogNormal":
        with np.errstate(divide="ignore"):
            for k in ("x", "tl", "tr"):
                data[k] = np.log(np.asarray(data[k], dtype=float) / 100)
    dist = getattr(sp, name)
    model = _quietly(dist.fit, **data)
    assert len(model.other_peaks) == 2
    # Each is a top: lower at every point about it
    surv = sp.SurpyvalData(**data)

    def ll(p):
        return -float(dist._neg_ll_func(surv, *p, 0.0, 0.0, 1.0))

    top = -model.neg_ll()
    for peak in model.other_peaks:
        assert ll(peak.params) == pytest.approx(top - peak.below, abs=1e-6)
        place, spread = peak.params
        for i, j in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1)):
            near = [place + 0.05 * i * spread, spread * (1 + 0.05 * j)]
            assert ll(near) < ll(peak.params)


@pytest.mark.parametrize("name", ["Weibull", "Gumbel"])
def test_two_peaks_near_and_far(name):
    # The same data on the log of the age
    data = dict(THREE)
    if name == "Gumbel":
        with np.errstate(divide="ignore"):
            for k in ("x", "tl", "tr"):
                data[k] = np.log(np.asarray(data[k], dtype=float))
    model = _quietly(getattr(sp, name).fit, **data)
    below = [p.below for p in model.other_peaks]
    np.testing.assert_allclose(below, [0.69035, 4.82048], atol=1e-4)


def test_the_mirror_image():
    # A GumbelLEV on -y is a Gumbel on y
    y = {k: np.asarray(THREE[k], dtype=float) for k in ("x", "tl", "tr")}
    with np.errstate(divide="ignore"):
        y = {k: np.log(v) for k, v in y.items()}
    c = np.array(THREE["c"])
    one = _quietly(sp.Gumbel.fit, **y, c=c, n=THREE["n"])
    other = _quietly(
        sp.GumbelLEV.fit,
        x=-y["x"][:, ::-1],
        c=np.where(np.abs(c) == 1, -c, c),
        n=THREE["n"],
        tl=-y["tr"],
        tr=-y["tl"],
    )
    np.testing.assert_allclose(other.params, one.params * [-1, 1], rtol=1e-4)
    assert len(other.other_peaks) == len(one.other_peaks) == 2
    for a, b in zip(one.other_peaks, other.other_peaks):
        np.testing.assert_allclose(b.params, a.params * [-1, 1], rtol=1e-4)
        assert a.below == pytest.approx(b.below, abs=1e-6)


def test_a_gompertz_with_two_peaks():
    # counting_peaks.rst: at the growths -0.05151 and 0.00067
    x = [1, 2, 2, 6, 19, 21, 28, 50]
    model = _quietly(sp.Gompertz.fit, x, tr=200)
    at = [model.params[0], *(p.params[0] for p in model.other_peaks)]
    np.testing.assert_allclose(sorted(at), [-0.05151, 0.00067], atol=1e-5)


@pytest.mark.parametrize("name", list(oc.FAMILIES))
@pytest.mark.parametrize("kind", ["exact", "mixed", "looked at once"])
def test_the_likelihood_is_the_package_s(name, kind):
    rng = np.random.default_rng([2390, list(oc.FAMILIES).index(name)])
    x = np.sort(rng.uniform(1.0, 9.0, 12))
    c = {"exact": [0], "mixed": [0, 1, 2, -1], "looked at once": [-1, 1]}
    c = np.resize(c[kind], 12)
    X = np.c_[x, np.where(c == 2, x + 0.7, x)]
    data = sp.SurpyvalData(
        x=X,
        c=c,
        tl=np.resize([-inf, x[0] / 2], 12),
        tr=np.resize([11, inf], 12),
    )
    dist = getattr(sp, name[:-1])
    curve = oc.curve_of(dist, data)
    assert curve is not None
    slopes = [0.3, 2.0, 9.0] + [-3.0, 0.0] * (name == "Gompertz_")
    for b in slopes:
        best = oc.follow(curve, b)
        for off in (0.0, -1.0, 0.8):
            log_k = best.log_k + off if np.isfinite(best.log_k[0]) else [off]
            value = oc.likelihood(curve, b, log_k)[0]
            params = oc.params_at(curve, b, float(log_k[0]))
            own = -float(dist._neg_ll_func(data, *params, 0.0, 0.0, 1.0))
            assert value == pytest.approx(own, rel=1e-9, abs=1e-9)
            assert value <= best.value[0] + 1e-9


def test_far_out_against_60_digits():
    # The one curve at slopes at which the terms are e^1000 and more
    data = _built(3, 40, 2000)
    curve = oc.curve_of(sp.Weibull, sp.SurpyvalData(**data))
    b = np.array([1e-4, 3.0, 2e3, 1e5])
    along = oc.follow(curve, b)
    with mp.workdps(60):
        for slope, log_k, value in zip(b, along.log_k, along.value):
            s, c = mp.mpf(float(slope)), mp.mpf(float(log_k))

            def E(low, high, span):
                if span == 0:
                    return mp.mpf(0)
                if high == inf:
                    return mp.inf
                v = s * mp.mpf(float(span))
                share = mp.mpf(1) if low == -inf else -mp.expm1(-v)
                return mp.exp(c + s * mp.mpf(float(high))) * share / s

            def phi(v):
                return mp.mpf(0) if v == mp.inf else mp.log(-mp.expm1(-v))

            total = mp.mpf(curve.density)
            for i in range(len(curve.n)):
                l, p, q, r = (float(v[i]) for v in curve[:4])
                before, across, window = (float(v[i]) for v in curve[4:7])
                total += float(curve.n[i]) * (
                    phi(E(p, q, across))
                    - phi(E(l, r, window))
                    - E(l, p, before)
                )
            assert float(total) == pytest.approx(value, abs=1e-6)


def test_the_mean_and_variance_of_a_stretch_against_40_digits():
    low = np.array([-inf, -3.0, 0.5, 40.0, -60.0, 1e4, -0.2, 7.0, -inf, 2.0])
    span = np.array([inf, inf, 1.0, 0.3, 5.0, 1e-3, 1e-3, inf, inf, 1e-6])
    high = np.where(np.isinf(low), 1.5, low + span)
    high[0] = inf
    mean, variance = oc._mean_and_variance(low, high, span)
    with mp.workdps(40):
        for a, t, b, m, v in zip(low, span, high, mean, variance):
            # (over a stretch with nearly all of the chance, from its likely
            # end, so that nothing underflows)
            near = a if a > 0 else (b if b < 0 else 0.0)
            ends = [
                mp.mpf(float(a)) if a > -inf else mp.mpf(-40),
                (
                    mp.mpf(float(a)) + mp.mpf(float(t))
                    if a > -inf and t < inf
                    else mp.mpf(float(b) if b < inf else max(40.0, a + 40))
                ),
            ]
            c = mp.mpf(float(near))
            if a > 0 and t == inf:
                ends[1] = ends[0] + 40

            def f(z, k):
                return z**k * mp.exp(-(z - c) * (z + c) / 2)

            points = mp.linspace(ends[0], ends[1], 60)
            total, one, two = (
                mp.quad(lambda z, k=k: f(z, k), points) for k in range(3)
            )
            one, two = one / total, two / total
            assert m == pytest.approx(float(one), rel=1e-9, abs=1e-9)
            assert v == pytest.approx(float(two - one**2), abs=1e-3)


def test_no_best_value_is_no_peak():
    # The power law in the windows is the best: k falls to 0
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    tr = np.full(6, 6.5)
    curve = oc.curve_of(sp.Weibull, sp.SurpyvalData(x=x, tr=tr))
    along = oc.follow(curve, np.logspace(-3, 1, 60))
    edge = np.isneginf(along.log_k)
    assert edge.any() and np.isfinite(along.value[edge]).all()
    for top in oc.every_peak(curve):
        assert np.all(np.isfinite(top.params))


def test_a_peak_right_beside_the_shapes_without_a_best_scale():
    # The highest point of the grid is over there, the top is not
    data = {"x": [3.5, 4.1, 5.0, 5.6, 6.4, 7.7, 7.9], "tr": np.full(7, 8.0)}
    curve = oc.curve_of(sp.Gumbel, sp.SurpyvalData(**data))
    b = np.logspace(-1, 1.5, 400)
    along = oc.follow(curve, b)
    best = int(
        np.argmax(np.where(np.isfinite(along.log_k), along.value, -inf))
    )
    inside = np.isfinite(along.log_k[best - 1 : best + 2]).all()
    found = oc.every_peak(curve)
    assert bool(found) == bool(inside)


def test_lr_bounds_that_leave_a_piece_out():
    model = _quietly(sp.Weibull.fit, **THREE)
    with pytest.warns(UserWarning, match="leaves out") as said:
        bound = model.cb(100, method="lr")
    np.testing.assert_allclose(bound, [0.0138, 0.1783], atol=1e-4)
    assert "0.95 likelihood-ratio bound on sf" in str(said[0].message)
    # At 100 the other peak has a sf of 0.458
    assert "0.4578" in str(said[0].message)
    # one-sided on the side where the other peak is, and on the other
    with pytest.warns(UserWarning, match="leaves out"):
        model.cb(100, method="lr", bound="upper")
    with pytest.warns(UserWarning, match="leaves out"):
        model.param_cb("beta", method="lr")
    with pytest.warns(UserWarning, match="leaves out"):
        model.quantile_cb(0.1, method="lr")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.cb(100, method="lr", bound="lower")
        # (a test of a level at which that peak is rejected)
        model.cb(100, method="lr", alpha_ci=0.4)
        model.cb(100, method="wald")


def test_a_saved_model_and_another_unit():
    model = _quietly(sp.Weibull.fit, **THREE)
    back = sp.from_dict(json.loads(json.dumps(model.to_dict())))
    slower = model.rescale_time(10)
    assert len(back.other_peaks) == len(slower.other_peaks) == 2
    for a, b, c in zip(
        model.other_peaks, back.other_peaks, slower.other_peaks
    ):
        assert a.params.tolist() == b.params.tolist() and a.below == b.below
        np.testing.assert_allclose(c.params, a.params / [10, 1])
        assert c.below == a.below


@pytest.mark.parametrize("w", [0.5, 4.0])
def test_weights(w):
    model = _quietly(sp.Weibull.fit, **THREE)
    weighted = _quietly(sp.Weibull.fit, **THREE, w=np.full(8, w))
    for a, b in zip(model.other_peaks, weighted.other_peaks):
        assert b.below == pytest.approx(w * a.below, rel=1e-6)


def test_who_is_not_asked(monkeypatch):
    # (loaded when first needed: it would keep what is put in place here)
    import surpyval.univariate.parametric._existence  # noqa: F401

    def never(*args):
        raise AssertionError("asked")

    monkeypatch.setattr(oc, "curve_of", never)
    # One peak is proven already
    assert sp.Weibull.fit([1, 2, 3, 4], c=[0, 1, 0, 1]).other_peaks == []
    assert sp.Weibull.fit([2, 3, 4, 5], tl=1).other_peaks == []
    # Not covered
    x, tr = [1.0, 2, 3, 4, 6], 9
    for fit in (
        lambda: sp.Weibull.fit(x, tr=tr, fixed={"beta": 1.2}),
        lambda: sp.Weibull.fit(x, tr=tr, lfp=True),
        lambda: sp.Weibull.fit(x, tr=tr, offset=True),
        lambda: sp.Weibull.fit(x, tr=tr, hr=2.0),
    ):
        assert _quietly(fit).other_peaks == []


def test_a_search_that_fails_leaves_the_fit(monkeypatch):
    x, tr = [1.0, 2, 3, 4, 6], 30
    model = sp.Weibull.fit(x, tr=tr)

    def fails(curve):
        raise FloatingPointError("no")

    monkeypatch.setattr(oc, "every_peak", fails)
    again = sp.Weibull.fit(x, tr=tr)
    assert again.params.tolist() == model.params.tolist()


def test_refits_take_the_highest_peak_and_say_nothing():
    model = _quietly(sp.Weibull.fit, **THREE)
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*nearly as well.*")
        low, high = model.cb(
            100, method="bootstrap", n_boot=40, random_state=1
        )
    assert low < model.sf(100) < high


def test_a_limit_that_is_higher_is_no_peak_and_is_told():
    # The curve rises all the way as the shape falls (in 60 digits: by 4e-11
    # at -4, 8e-15 at -6): one in six fails at once, and the rest never do
    data = {
        "x": [5.93462, 8.51705, 13.82631],
        "c": [-1, 1, -1],
        "n": [1, 5, 2],
        "tl": [0, 0, 2.75767],
        "tr": [inf, inf, 94.4956],
    }
    with pytest.warns(UserWarning, match="local maximum") as said:
        model = sp.Gompertz.fit(**data)
    assert len(said) == 1
    text = str(said[0].message)
    assert "fails at its entry or never" in text and "-2.703367" in text
    assert -model.neg_ll() == pytest.approx(-4.005525, abs=1e-5)
    assert model.maximum == "local maximum" and model.other_peaks == []


def test_a_likelihood_next_to_1_is_no_peak():
    data = {
        "x": [[130.61459, 130.61459], [114.67222, 2866.9553]]
        + [[26.8001, 26.8001]],
        "c": [-1, 2, 1],
        "n": [60, 2, 20],
        "tl": [7.89222, 2.31886, 7.90385],
        "tr": [inf, 9655.98854, 102.74829],
    }
    # (any age after 114.67 and up to 130.61 explains every row)
    with pytest.raises(NoFiniteMaximumError, match="single failure time"):
        sp.Gompertz.fit(**data)


def test_a_peak_whose_grid_point_has_no_best_rate():
    model = _quietly(
        sp.Gompertz.fit,
        [148.413, 1, 28.032, 28.032],
        n=[5, 2, 20, 1],
        tr=[810.045, 6.835, 102.382, 368.969],
    )
    (other,) = model.other_peaks
    assert other.params[0] == pytest.approx(-0.01162, abs=1e-5)
    assert other.below == pytest.approx(0.0228, abs=1e-4)


@pytest.mark.parametrize("seed", range(12))
def test_no_listed_peak_is_above_the_fit(seed):
    rng = np.random.default_rng([2390, 9, seed])
    n = int(rng.integers(3, 8))
    x = np.exp(rng.uniform(0, 5, n))
    c = rng.choice([-1, 0, 1], n)
    tl = np.where(rng.random(n) < 0.5, x * rng.uniform(0, 1, n), 0.0)
    tr = np.where(rng.random(n) < 0.6, x * np.exp(3 * rng.random(n)), inf)
    data = {"x": x, "c": c, "n": rng.integers(1, 30, n), "tl": tl, "tr": tr}
    for name in ("Weibull", "Gompertz", "LogNormal"):
        dist = getattr(sp, name)
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            try:
                model = dist.fit(**data)
            except ValueError:
                continue
        assert all(peak.below > 0 for peak in model.other_peaks)
        assert not any("only -" in str(w.message) for w in said)


def test_another_model_s_baseline_says_nothing():
    Z = np.resize([0.0, 1.0], 8)[:, None]
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        sp.WeibullDistributional.fit(Z=Z, **THREE)
        sp.Weibull._fit_from_surpyval_data(sp.SurpyvalData(**THREE))
    assert not any("nearly as well" in str(w.message) for w in said)


def test_a_failure_at_age_0_is_not_on_the_curve():
    # (on the log of the age it is at minus infinity)
    data = sp.SurpyvalData([0.0, 3.0, 5.0], tr=9.0)
    assert oc.curve_of(sp.Weibull, data) is None


def test_many_rows_are_looked_at_by_a_few():
    # The three-peak data a hundred units at a time, each age a little apart
    rng = np.random.default_rng(2390)
    rows = {
        k: np.repeat(np.asarray(v, float), 100, axis=0)
        for k, v in THREE.items()
        if k != "n"
    }
    rows["n"] = np.repeat(THREE["n"], 100)
    rows["x"] = rows["x"] * np.exp(1e-5 * rng.normal(size=(800, 1)))
    curve = oc.curve_of(sp.Weibull, sp.SurpyvalData(**rows))
    assert len(curve.n) > oc._MANY
    found = oc.every_peak(curve)
    assert len(found) == 3
    for one, (params, _) in zip(found, PEAKS):
        np.testing.assert_allclose(one.params, params, rtol=2e-3)
    # Equal rows are put together, and then nothing is left out
    same = {
        k: np.repeat(np.asarray(v, float), 100, axis=0)
        for k, v in THREE.items()
    }
    curve = oc.curve_of(sp.Weibull, sp.SurpyvalData(**same))
    few, whole = oc._fewer(curve)
    assert whole and len(few.n) == 8 and few.n.sum() == curve.n.sum()
    assert len(oc.every_peak(curve)) == 3


def test_a_window_s_bound_is_told_of_in_its_own_words():
    model = _quietly(sp.Weibull.fit, **THREE)
    with pytest.warns(UserWarning, match="on sf over the window") as said:
        low, high = model.cs_cb(60, 40, method="lr", on="sf")
    other = sp.Weibull.from_params(model.other_peaks[0].params)
    value = float(other.sf(100) / other.sf(40))
    assert not low <= value <= high
    assert f"is {value:.4g}" in str(said[0].message)


#: Its second peak is 0.004 above the dip beside it, and stands between two
#: points of the grid
NARROW = {
    "x": [[v, v] for v in (6.546, 8.522, 9.297, 159.864)]
    + [[5.592, 279.583], [4.272, 213.586]]
    + [[v, v] for v in (5.561, 12.12, 20)],
    "c": [-1, -1, -1, -1, 2, 2, 1, 1, 0],
    "n": [3, 15, 6, 30, 7, 18, 48, 26, 1],
    "tl": [0, 0, 0, 0, 0, 2, 2, 2, 0],
    "tr": [600, 30, 600, 600, 600, inf, inf, inf, inf],
}


def test_a_peak_between_two_points_of_the_grid_is_told_too(monkeypatch):
    with pytest.warns(UserWarning, match="nearly as well"):
        model = sp.Weibull.fit(**NARROW)
    np.testing.assert_allclose(model.params, [36.53, 0.7431], rtol=1e-3)
    (other,) = model.other_peaks
    np.testing.assert_allclose(other.params, [31.44, 0.2849], rtol=1e-3)
    assert other.below == pytest.approx(1.37, abs=0.01)
    # (the grid alone does not have it)
    monkeypatch.setattr(
        oc, "_looked_between", lambda curve, b, along: (b, along)
    )
    curve = oc.curve_of(sp.Weibull, model.surv_data)
    assert len(oc.every_peak(curve)) == 1


@pytest.mark.parametrize("law", ["Weibull", "GumbelLEV", "LogNormal"])
def test_as_many_peaks_as_a_fine_grid_has(law, monkeypatch):
    """Data like those above, moved at random: a third have several peaks."""
    several = 0
    for seed in range(20):
        rng = np.random.default_rng([2390, 21, seed])
        move = np.exp(rng.choice([0.05, 0.2]) * rng.normal(size=(9, 1)))
        x = np.array(NARROW["x"]) * move
        n = np.ceil(NARROW["n"] * np.exp(0.3 * rng.normal(size=9)))
        c, tl, tr = (np.array(NARROW[k]) for k in ("c", "tl", "tr"))
        tl = np.where(tl < x[:, 0], tl, 0.5 * x[:, 0])
        tr = np.where(tr > x[:, 1], tr, 2.0 * x[:, 1])
        if law == "GumbelLEV":
            with np.errstate(divide="ignore"):
                x, tl, tr = -np.log(x[:, ::-1]), -np.log(tr), -np.log(tl)
            c = np.where(c == 2, 2, -c)
        data = sp.SurpyvalData(x, c=c, n=n, tl=tl, tr=tr)
        curve = oc.curve_of(getattr(sp, law), data)
        found = oc.every_peak(curve)
        with monkeypatch.context() as patch:
            patch.setattr(oc, "_A_DECADE", 300)
            b = oc._grid(curve)
        along = oc.follow(curve, b)
        fine = oc._humps(along.value, np.isfinite(along.log_k))
        assert len(found) == len(fine)
        several += len(fine) > 1
    assert several >= 3
