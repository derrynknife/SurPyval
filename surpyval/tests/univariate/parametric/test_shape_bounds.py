"""Likelihood-ratio bounds of an ExpoWeibull and a GeneralizedGamma from the
ceiling over every shape (``_shape_bounds``;
``docs/proofs/quick_shapes.rst``)."""

import functools
import warnings

import numpy as np
import pytest
from scipy.optimize import minimize, minimize_scalar

import surpyval as sp
from surpyval.univariate.parametric import _shape_bounds as own

CRIT = 3.841458820694124
BOTH = (True, True)
FAMILIES = ["ExpoWeibull", "GeneralizedGamma"]


def _kinds():
    """Rows of every kind."""
    x = [2.1, 3.4, 4.0, 4.6, 5.2, 5.9, 6.3, 7.7, 8.8, 11.0, 3.0, 9.0, [4, 6]]
    c = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 1, 2]
    n = [5, 5, 10, 5, 5, 5, 5, 5, 5, 5, 5, 15, 10]
    return {"x": x, "c": c, "n": n}


@functools.lru_cache
def fitted(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(**_kinds())
        found = own.for_model(model, model._lr_searches()._lr_full_neg_ll)
    return model, found


def deviance(model, params):
    best = model._lr_searches()._lr_reference_nll()
    at = model.dist._neg_ll_func(model.surv_data, *params, 0.0, 0.0, 1.0)
    return 2 * (float(at) - best)


@pytest.mark.parametrize("name", FAMILIES)
def test_the_ends_are_those_of_the_searches(name, searched_for):
    """An independent way to the same ends."""
    x = _kinds()["x"][:10]
    model = getattr(sp, name).fit(x, n=[5] * 10)
    found = own.for_model(model, model._lr_searches()._lr_full_neg_ll)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sf = model.cb([6.0], on="sf", method="lr")
    ends = np.column_stack(found.band(np.array([6.0]), None, "sf", CRIT, BOTH))
    np.testing.assert_allclose(ends, sf, rtol=1e-7)


@pytest.mark.parametrize("name", FAMILIES)
def test_no_allowed_member_is_outside(name):
    """Members drawn at random, by the family's own functions."""
    model, found = fitted(name)
    t = np.array([3.0, 5.0, 10.0])
    low, high = found.band(t, None, "sf", CRIT, BOTH)
    assert np.all(np.isfinite(low) & np.isfinite(high))
    rng = np.random.default_rng(20261228)
    hat = np.asarray(model.params, dtype=float)
    inside, least, most = 0, np.ones(3), np.zeros(3)
    for _ in range(4000):
        move = rng.normal(size=3) * rng.choice([0.1, 0.3, 1.0])
        if name == "ExpoWeibull":
            params = hat * np.exp(move)
        else:
            params = hat + move * [0.4, 0.3, 1.0]
        with np.errstate(all="ignore"):
            if not (params[1] > 0 and deviance(model, params) <= CRIT):
                continue
            sf = model.dist.sf(t, *params)
        inside += 1
        least, most = np.minimum(least, sf), np.maximum(most, sf)
    assert inside > 100
    assert np.all(least >= low - 1e-9) and np.all(most <= high + 1e-9)


@pytest.mark.parametrize("name", FAMILIES)
def test_the_functions_and_the_quantiles_agree(name):
    model, found = fitted(name)
    t = np.array([4.0])
    sf = found.band(t, None, "sf", CRIT, BOTH)
    ff = found.band(t, None, "ff", CRIT, BOTH)
    Hf = found.band(t, None, "Hf", CRIT, BOTH)
    for i in (0, 1):
        np.testing.assert_allclose(sf[i], 1 - ff[1 - i], rtol=1e-9)
        np.testing.assert_allclose(sf[i], np.exp(-Hf[1 - i]), rtol=1e-9)
        # The end of the quantile is the age at which the function's is 1 - p
        at = found.quantiles(1 - sf[i], None, CRIT, BOTH)[i]
        np.testing.assert_allclose(at, t, rtol=1e-6)


#: The sample is `draw(213)` of `research/quick_bounds/study.py`, whose
#: referee has the end 376.5483 (the search stopped at 347.78, in silence)
AGES = """179.1182794759963 -660.4578185067827 58.72640811215798
-391.21813378565207 -82.34722067088799 70.52422052034376 186.27851540488152
-53.07744319987161 -354.5384335081691 -30.383993404612696 363.22918240793473
638.4596446207997 87.67218974294754 287.253233606631 -122.18513935683009
43.843581507397474 -276.6777825682878 118.49408592868659 11.09004375234798
-177.8732145026891 -60.79846714367377 110.40713701319088 -217.80245087498147
-788.9155692491829 -103.10745512753813 215.2864204048534 379.2231296691734
-37.41245121375426 -279.5064448656796 -20.352016641245374 -309.08161644787066
580.3414587652561 -112.66478530396037 -175.1868858193621 27.795716590252773
280.1655567059184 -242.86024316478174 -64.65965392387231 -159.31166893812022
-54.256665782694505 -39.6404364075406 66.13319764971234 337.42312451400477
352.48721927820264 -131.69454595311996 -166.65437075569307 -88.25179266667514
-275.8829221472473 -319.94722014122306 -562.6905136704596 170.06426645244844
434.70046448020815 272.09930640047054 -372.15285866715743 36.89974299200567
-105.44262598198122 66.16225744822943 -66.57027414364703 -422.2039722353481
45.42357864627318"""


@functools.lru_cache
def to_a_power_law():
    signed = np.array(AGES.split(), dtype=float)
    model = sp.GeneralizedGamma.fit(np.abs(signed), c=(signed > 0).astype(int))
    return signed, model


def test_an_end_that_is_a_limit_law():
    """The furthest of the region is a power law cut off, which no member
    is."""
    signed, model = to_a_power_law()
    low, high = model.quantile_cb([0.5], method="lr")[0]
    assert high == pytest.approx(376.5483, abs=1e-4)
    # The law of the end: F = (x / b)^r up to the last failure b
    b = np.max(-signed)
    r = np.log(0.5) / np.log(high / b)
    failed, running = -signed[signed < 0], signed[signed > 0]
    ll = np.sum(np.log(r) + r * np.log(failed / b) - np.log(failed))
    ll += np.sum(np.log1p(-((running / b) ** r)))
    assert 2 * (-ll - model.neg_ll()) == pytest.approx(CRIT, abs=1e-6)


def test_a_place_that_is_not_the_end_is_not_shown():
    """Neither one inside the region nor one on its edge beside the end."""
    _, found = fitted("GeneralizedGamma")
    region, level = found.region, found._level(CRIT)
    y = found._ages(np.array([5.0]))
    of_hat = float(region._psi(True, region.hat[None], y)[0][0])
    with np.errstate(all="ignore"):
        start = region._start(True, level, y)
        end = region._newton(True, level, start, y)
        for at_level in (level + 0.1 * CRIT, level + 1e-4 * CRIT):
            other = region._newton(True, at_level, start, y)
            assert np.isfinite(other.psi[0]) and other.psi[0] < end.psi[0]
            region.left = 5_000
            shown, _ = region._furthest(
                True, level, other, float(y[0]), of_hat, None
            )
            assert not shown
        region.left = 5_000
        assert region._furthest(True, level, end, float(y[0]), of_hat, None)[0]


@pytest.mark.parametrize("name", FAMILIES)
def test_a_ceiling_over_some_shapes(name):
    """It is asked of those alone, and no member of them is above it."""
    _, found = fitted(name)
    region = found.region
    family, rows, hat = region.family, region.data.rows, region.hat
    for part in ((hat[0] + 1.0, np.inf), (-np.inf, hat[0] - 1.0)):
        near = part[0] if np.isfinite(part[0]) else part[1]
        shapes = near + np.sign(near - hat[0]) * np.linspace(0, 3, 40)
        with np.errstate(all="ignore"):
            one = np.ones(40)
            top = own.climb(
                family.law, rows, shapes, one * hat[1], one * hat[2]
            )
            best = float(np.nanmax(top.value))
            assert best < region.value - 1e-3
            start = (shapes[0], float(top.rho[0]), float(top.a[0]))
            over = family.ceiling(
                rows, start, best + 1e-4, 1e-4, 5_000, between=part
            )
            under = family.ceiling(
                rows, start, best - 1e-4, 1e-4, 5_000, between=part
            )
        assert over.highest is not None and over.highest >= best - 1e-9
        assert under.highest is None


@pytest.mark.parametrize(
    "more",
    [
        {"tl": 1.0},
        {"fixed": {"mu": 1.0}},
        {"lfp": True},
        {"offset": True},
    ],
)
def test_what_the_theorems_do_not_cover_is_left(more):
    x = _kinds()["x"][:10]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.GeneralizedGamma.fit(x, **more)
    searches = getattr(model._lr_searches(), "_lr_full_neg_ll", None)
    assert own.for_model(model, searches) is None


def test_another_likelihood_is_left():
    model, _ = fitted("ExpoWeibull")
    assert own.for_model(model, lambda p: model.neg_ll() + 1e-3) is None


def test_a_sample_of_many_ages_is_left():
    x = np.random.default_rng(5).weibull(2.0, 1_100) * 10
    model = sp.GeneralizedGamma.fit(x)
    assert own.for_model(model, model.neg_ll) is None


def test_a_side_that_is_not_shown_is_searched_for(monkeypatch):
    """That side alone is the searches', and nothing is asked twice."""
    model = sp.GeneralizedGamma.fit(_kinds()["x"][:10], n=[5] * 10)
    whole = model.cb([6.0, 8.0], on="sf", method="lr")
    ends = own.Region.ends
    asked = []

    def one_side(self, alive, level, y, value=None):
        out = ends(self, alive, level, y, value)
        asked.append(alive)
        if alive:
            out[0] = np.nan
        return out

    def searched(self, t, on, alpha_ci, bound):
        np.testing.assert_array_equal(t, [6.0])
        return np.array([[0.25, 0.75]])

    monkeypatch.setattr(own.Region, "ends", one_side)
    searches = type(model._lr_searches()._lr_of_functions())
    monkeypatch.setattr(searches, "_cb_lr", searched)
    monkeypatch.setattr(
        type(model), "_lr_out_to_a_second_range", lambda self, out, *_: out
    )
    found = model.cb([6.0, 8.0], on="sf", method="lr")
    whole[0, 1] = 0.75
    np.testing.assert_array_equal(found, whole)
    assert asked == [False, True]


def test_small_shapes_are_settled_by_a_law_below_only():
    """Beside the end at a power law: a little beyond it nothing is, a little
    before it the members next to the law are, and the ceiling over larger
    and larger shapes says so."""
    _, model = to_a_power_law()
    found = own.for_model(model, model._lr_searches()._lr_full_neg_ll)
    region, level = found.region, found._level(CRIT)
    y = float(found._ages(np.array([376.5483]))[0])
    with np.errstate(all="ignore"):
        psi, m, _ = region._limit_end(True, level, y, 0)
        start = region._over_the_shapes(True, level, y, None).at[0], m
        for top, right in ((psi + 1e-4, True), (psi - 1e-4, False)):
            region.left = 15_000
            shown, _ = region._none_above(
                True, y, top, level, start, (-np.inf, np.inf), True
            )
            assert shown is right
        # (with the unit at y the best shape is the largest there is)
        rows, family = region._with(True, y, m), region.family
        shapes = np.linspace(1.0, 3.0, 20)
        one = np.ones(20)
        ends = own.climb(family.law, rows, shapes, shapes, 0 * one)
        i = int(np.argmax(ends.value))
        assert i == 19
        at = (shapes[i], float(ends.rho[i]), float(ends.a[i]))
        best = float(ends.value[i])
        for target, right in ((best + 1e-4, True), (best - 1e-4, False)):
            over = family.ceiling(
                rows, at, target, 1e-4, 5_000, between=(1.0, 3.0)
            )
            assert (over.highest is not None) is right


def test_the_parts_cover_every_shape(monkeypatch):
    """Where one multiplier is not enough, the shapes are cut in two."""
    _, found = fitted("GeneralizedGamma")
    region, level = found.region, found._level(CRIT)
    y = found._ages(np.array([5.0]))
    parts, turns = [], [2.0, 4.0, -3.0]
    ceiling = region.family.ceiling

    def fake(rows, at, target, within, most, between, **more):
        low, high = between
        if turns and low < turns[0] < high:
            shape = turns.pop(0)
            member = (shape, region.hat[1], region.hat[2])
            return ceiling(rows, at, target, within, 1)._replace(
                highest=None, best=target + 1, member=member, shapes=1
            )
        parts.append(between)
        return ceiling(rows, at, target, within, 1)._replace(
            highest=target - 1, shapes=1
        )

    with np.errstate(all="ignore"):
        start = region._start(True, level, y)
        end = region._newton(True, level, start, y)
        region.left = 1_000
        monkeypatch.setattr(
            region, "family", region.family._replace(ceiling=fake)
        )
        top = float(end.psi[0]) + 1e-3
        shown, _ = region._none_above(
            True,
            float(y[0]),
            top,
            level,
            (end.at[0], float(end.m[0])),
            (-np.inf, np.inf),
        )
    assert shown and not turns
    parts.sort()
    assert parts[0][0] == -np.inf and parts[-1][1] == np.inf
    assert len(parts) == 4
    assert all(a[1] == b[0] for a, b in zip(parts, parts[1:]))


#: 20 failures and 14 units still running at 3.372: the search had the lower
#: end of the median at 2.9780, and the upper at 3.5369
FAILED = [1.77, 2.846, 2.675, 1.646, 2.976, 2.069, 2.895, 3.329, 2.048, 3.302]
FAILED += [3.361, 1.885, 3.257, 3.052, 1.705, 2.336, 3.038, 3.127, 3.285, 2.61]


def test_the_median_of_a_sample_on_the_way_to_a_power_law():
    """Both ends, by a search of the test's own for the best member with that
    median."""
    model = sp.GeneralizedGamma.fit(
        FAILED + [3.372] * 14, c=[0] * 20 + [1] * 14
    )
    low, high = model.quantile_cb([0.5], method="lr")[0]
    assert low == pytest.approx(2.922066, rel=1e-6)
    assert high == pytest.approx(3.571290, rel=1e-6)

    def drop(median):
        def of(v):
            sigma, Q = np.exp(v[0]), v[1]
            if not (abs(Q) < 8 and 1e-4 < sigma < 1e3):
                return 1e6
            at = np.log(model.dist.qf(0.5, 0.0, sigma, Q))
            out = deviance(model, (np.log(median) - at, sigma, Q))
            return out if np.isfinite(out) else 1e6

        starts = [(-1.5, 0.0), (-2.0, 1.0), (-2.0, 3.0), (-1.0, -1.0)]
        tight = {"xatol": 1e-9, "fatol": 1e-11, "maxiter": 900}
        with np.errstate(all="ignore"):
            return min(
                minimize(of, v, method="Nelder-Mead", options=tight).fun
                for v in starts
            )

    assert drop(low) == pytest.approx(CRIT, abs=1e-5)
    assert drop(high) == pytest.approx(CRIT, abs=1e-5)
    assert max(drop(2.9780), drop(3.5369)) < CRIT - 0.1


def test_one_side_shown_is_the_same_in_a_two_sided_bound():
    """Of a sample of intervals whose lower end is a power law's: the search
    stopped at 0.62936, and gave that where its other side was asked for
    too."""
    model = sp.GeneralizedGamma.fit(
        xl=[0.5377, 0.4516, 0.5562, 1.0434, 0.7612, 0.3955]
        + [0.7041, 0.7658, 0.6808, 1.1775, 1.1914],
        xr=[0.5377, 0.4516, np.inf, 1.0434, 0.7612, 0.3955]
        + [0.7041, 0.7658, 0.6808, 1.1775, 1.1914],
        n=[5, 5, 5, 2, 1, 7, 2, 7, 3, 6, 6],
    )
    both = model.quantile_cb([0.5], method="lr")[0]
    one = model.quantile_cb([0.5], alpha_ci=0.025, bound="lower", method="lr")
    assert both[0] == pytest.approx(0.52853, abs=1e-5)
    assert one[0] == pytest.approx(both[0], rel=1e-8)


@pytest.mark.parametrize("name", FAMILIES)
def test_an_end_does_not_hang_on_what_else_is_asked(name):
    """To the last bit: a band is its points each alone, in any order, and
    the same after other bounds."""
    model, _ = fitted(name)
    _, found = fitted.__wrapped__(name)
    t = np.array([3.0, 5.0, 10.0])
    band = np.column_stack(found.band(t, None, "sf", CRIT, BOTH))
    back = np.column_stack(found.band(t[::-1], None, "sf", CRIT, BOTH))
    np.testing.assert_array_equal(back[::-1], band)
    _, fresh = fitted.__wrapped__(name)
    fresh.quantiles([0.3], None, 2.0, BOTH)
    for i in (1, 0, 2):
        for k, want in enumerate(((True, False), (False, True))):
            alone = fresh.band(t[i : i + 1], None, "sf", CRIT, want)[k]
            assert alone[0] == band[i, k]
    assert np.all(np.isfinite(band)) and model.maximum != "local maximum"


def test_a_ceiling_looks_between_the_shapes_it_has_tried():
    """The best member lies in the last stretch before the end of
    ``between``, between two shapes that are tried: a number just below it is
    not shown to be a ceiling, though every member met by then is below it."""
    family = own._FAMILIES["GeneralizedGamma_"]
    p = (np.arange(12) + 0.5) / 12
    x = sp.GeneralizedGamma.qf(p, 0.0, 1.0, 1.2)
    rows = own.scaled(x, x, np.full(12, 5_000.0)).rows
    shapes = np.linspace(0.8, 3.0, 400)
    one = np.ones(400)
    with np.errstate(all="ignore"):
        top = own.climb(family.law, rows, shapes, one, 0 * one)
        i = int(np.argmax(top.value))
        best, high = float(top.value[i]), 1.2 * shapes[i]
        assert 0 < i < 399
        start = (high, float(np.interp(high, shapes, top.rho)))
        start += (float(np.interp(high, shapes, top.a)),)
        for target, right in ((best + 0.1, True), (best - 0.1, False)):
            over = family.ceiling(
                rows, start, target, 0.1, 5_000, between=(0.5, high)
            )
            assert (over.highest is not None) is right


def test_a_level_that_leaves_the_estimate_out_is_left():
    """12 failures that the power law fits better by 0.9477, twice which is
    past the critical value of an 80% bound and not that of a 95% one."""
    x = [0.65, 1.33, 2.23, 3.78, 5.12, 6.78, 8.08, 8.91, 13.2, 17.49]
    x += [24.67, 27.01]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.ExpoWeibull.fit(x)
    found = own.for_model(model, model._lr_searches()._lr_full_neg_ll)
    assert 2 * found.below_top == pytest.approx(1.8954, abs=1e-3)
    t, p = np.array([5.0]), np.array([0.3])
    for crit, inside in ((1.642374415149818, False), (CRIT, True)):
        ends = found.band(t, None, "sf", crit, BOTH)
        ends += found.quantiles(p, None, crit, BOTH)
        assert np.isfinite(np.ravel(ends)).any() == inside


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("p", [0.1, 0.7])
def test_the_two_ends_at_one_shape_are_of_one_quantile(name, p):
    """The one from the chance to be alive and the other from that to have
    failed: at either end the member has failed by then with the chance
    ``p``, and the best member's quantile is between the two."""
    _, found = fitted(name)
    region, level = found.region, found._level(CRIT)
    shape = region.hat[:1]
    ages, asked = [], []
    joined = region._slices

    def slices(alive, level, y, value, shapes):
        asked.append((alive, value))
        return joined(alive, level, y, value, shapes)

    with np.errstate(all="ignore"):
        y = region._ages_of(region.hat[None], float(np.log1p(-p)), True)
        for alive, value in ((True, np.log1p(-p)), (False, np.log(p))):
            end, best = region._slices(
                alive, level, float(y[0]), float(value), shape
            )
            ages.append(float(end.y[0]))
            shares = [
                region.family.law.tails(
                    end.at[:, 1] * end.y - end.at[:, 2], end.at[:, 0]
                )[k]
                for k in (0, 1)
            ]
            np.testing.assert_allclose(np.exp(shares[0]), 1 - p, rtol=1e-8)
            np.testing.assert_allclose(np.exp(shares[1]), p, rtol=1e-8)
        assert ages[1] < y[0] < ages[0]
        # ... and so they are asked for together
        region._slices = slices
        try:
            region._joined(
                True,
                level,
                float(y[0]),
                float(np.log1p(-p)),
                float(shape[0]),
                ages[0],
            )
        finally:
            del region._slices
    np.testing.assert_allclose(
        [v for _, v in sorted(asked)], [np.log(p), np.log1p(-p)]
    )


def test_an_end_at_a_law_cut_off_past_the_last_failure():
    """The law's cut is no age of the sample there, and found to half the
    digits: the end has all of them. By a formula of the test's own."""
    x = np.array([2.411, 3.84, 4.956, 5.953, 6.903, 7.846, 8.816, 9.85])
    x = np.r_[x, 10.997, 12.347, 14.096, 16.954]
    c = np.array([0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0])
    n = np.array([1, 1, 2, 1, 1, 1, 1, 3, 1, 1, 1, 1])
    model = sp.GeneralizedGamma.fit(x, c=c, n=n)
    found = own.for_model(model, model._lr_searches()._lr_full_neg_ll)
    for t in (13.0, 14.0):
        end = found.band(np.array([t]), None, "sf", CRIT, (False, True))[1][0]

        def cut(log_r):
            # That of F = (x / b)^r with S(t) = end
            return t * (1 - end) ** (-1 / np.exp(log_r))

        def neg_ll(log_r):
            if not cut(log_r) > x.max():
                return 1e9
            log_f = np.exp(log_r) * np.log(x / cut(log_r))
            failed = log_r - np.log(x) + log_f
            each = np.where(c == 0, failed, np.log(-np.expm1(log_f)))
            return -float(np.sum(n * each))

        with np.errstate(all="ignore"):
            best = minimize_scalar(
                neg_ll,
                bounds=(0.0, 1.2),
                method="bounded",
                options={"xatol": 1e-11},
            )
        assert cut(best.x) > 1.01 * x.max()
        drop = 2 * (best.fun - model.neg_ll())
        assert drop == pytest.approx(CRIT, abs=1e-9)


#: 22 failures and units still running, with counts. Newton's method went to
#: a weight of 3e307 for the unit at an early age, and the call raised
EARLY = """0.7902972668415683 0.9799193525094072 -0.9995759956910778
0.929398811403698 1.0970723994305018 0.9384554658368397 0.9625739573412907
-0.2806810058214585 -0.7075058921682073 -1.41821645355728 0.5137565238251576
-0.23211548312506244 -1.9331230108262683 0.607562906938819 1.3322098852344155
0.7516567448207017 -0.675178912424005 0.8771452347526631 1.0988677780889489
0.8778212771989223 -0.8701640180096445 1.0840693796954228"""


def _early():
    signed = np.array(EARLY.split(), dtype=float)
    n = [2, 5, 7, 2, 2, 2, 3, 6, 5, 5, 1, 6, 6, 2, 5, 6, 1, 1, 2, 1, 5, 2]
    return sp.GeneralizedGamma.fit(
        np.abs(signed), c=(signed < 0).astype(int), n=n
    )


def test_a_chance_next_to_one_does_not_raise():
    model = _early()
    ask = dict(on="sf", method="lr", alpha_ci=0.01)
    low, high = model.cb([0.18569238650004996], **ask)[0]
    assert low < float(model.sf(0.18569238650004996)) <= high <= 1


@pytest.mark.parametrize("error", [ValueError, np.linalg.LinAlgError])
def test_a_step_that_fails_leaves_the_side_to_the_searches(error, monkeypatch):
    _, found = fitted("GeneralizedGamma")

    def fails(*args, **kwargs):
        raise error("on rows that no data have")

    monkeypatch.setattr(own.Region, "_none_above", fails)
    low, high = found.band(np.array([5.0]), None, "sf", CRIT, BOTH)
    assert np.isnan(low[0]) and np.isnan(high[0])


def test_a_law_of_a_weight_next_to_the_largest_double():
    from surpyval.univariate.parametric.distributions._cut_off_laws import (
        CutRows,
        from_a_cut,
    )

    rows = CutRows(
        np.array([1.0, 2.0]),
        np.ones(2),
        np.array([-np.inf]),
        np.array([3.0]),
        np.array([2.8e307]),
    )
    with np.errstate(all="ignore"):
        assert from_a_cut(rows) is None
