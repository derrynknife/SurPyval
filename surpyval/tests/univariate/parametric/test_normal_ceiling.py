"""The ceiling on the one curve of peaks for the Normal and the LogNormal
(``fitters/_normal_ceiling``, #2390), by Theorems 13 to 15 of
``docs/proofs/counting_peaks.rst``."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.univariate.parametric import test_curve_ceiling as others
from surpyval.tests.univariate.parametric.test_every_peak import THREE, _built
from surpyval.univariate.parametric.fitters import _curve_ceiling as cc
from surpyval.univariate.parametric.fitters import _normal_ceiling as nc
from surpyval.univariate.parametric.fitters import _one_curve as oc
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    best_limit,
)
from surpyval.utils.enclosures import trusted

mp = pytest.importorskip("mpmath")

inf = np.inf
LAWS = ["Normal", "LogNormal"]
THEOREMS = "proofs/counting_peaks: Theorems 13, 14 and 15"

needs_trust = pytest.mark.skipif(
    not trusted(), reason="numpy is less exact here than a proof needs"
)


def _sample(name, seed):
    return others._sample("Weibull" if name == "LogNormal" else name, seed)


def _curve(name, data):
    return oc.curve_of(getattr(sp, name), sp.SurpyvalData(**data))


def _fitted(name, data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name).fit(**data)


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("seed", range(8))
def test_nothing_on_a_strip_is_above_its_ceiling(name, seed):
    curve = _curve(name, _sample(name, seed))
    rng = np.random.default_rng([2390, 7, seed])
    lo = np.exp(rng.uniform(np.log(0.05), np.log(50.0), 30))
    hi = lo * (1.0 + np.exp(rng.uniform(np.log(1e-4), np.log(0.2), 30)))
    side = nc.side_of(curve)
    # (with no aim to reach, the least of all that are known)
    top = nc.over_strips(side, lo, hi, -inf)
    best = np.max(
        [
            oc.follow(curve, lo + share * (hi - lo)).value
            for share in np.linspace(0, 1, 11)
        ],
        axis=0,
    )
    assert np.all(top >= best)
    # and it is close where the strip is short: as the cube of its length
    short = hi < 1.002 * lo
    assert np.all((top - best)[short] < 1e-3 * np.sum(curve.n))


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("seed", range(8))
def test_nothing_beyond_an_end_is_above_its_bound(name, seed):
    curve = _curve(name, _sample(name, seed))
    side, shown = nc.side_of(curve), 0
    small, large = np.array([0.005, 0.03, 0.2]), np.array([8.0, 80.0, 800.0])
    for b, bound in zip(small, nc.below(side, small, -inf)):
        found = oc.follow(curve, np.geomspace(1e-5 * b, b, 40)).value
        assert bound >= np.max(found)
        shown += np.isfinite(bound)
    # the bound by a sum that is concave in the mean, on its own
    for b in small:
        found = oc.follow(curve, np.geomspace(1e-5 * b, b, 40)).value
        assert nc._level(curve, float(b)) >= np.max(found)
    for b, bound in zip(large, nc.beyond(curve, large)):
        found = oc.follow(curve, np.geomspace(b, 300 * b, 40)).value
        assert bound >= np.max(found)
        shown += np.isfinite(bound)
    assert shown >= 3


def test_the_rule_against_forty_digits():
    with mp.workdps(40):
        for at, weight in zip(nc._X[:20], nc._W[:20]):
            x = mp.findroot(
                lambda t: mp.legendre(40, t), 2 * mp.mpf(float(at)) - 1
            )
            slope = 40 * (x * mp.legendre(40, x) - mp.legendre(39, x))
            slope /= x * x - 1
            assert float(at) == float((1 + x) / 2)
            assert float(weight) == float(1 / ((1 - x * x) * slope**2))


@pytest.mark.parametrize(
    "low, high, k, eta",
    [
        (-0.2, 0.3, 40.0, 3.0),
        (-0.2, 0.3, 40.0, 90.0),
        (-0.4, -0.35, 1.1e6, 9.0e5),
        (0.1, 0.4, 0.0, -7.0),
        (-inf, 0.2, 3.0, 1.0),
        (0.1, inf, 0.01, -5.0),
    ],
)
def test_the_law_in_a_stretch_against_forty_digits(low, high, k, eta):
    some = nc.Stretches(*(np.array([v]) for v in (low, high, high - low, 1.0)))
    law = nc._law(some, np.array([k]), np.array([eta]))
    top, w, t = law.top[0, 0], law.weights[0, 0], law.ages[0, 0]
    with mp.workdps(40):
        fall = mp.mpf(eta) - mp.mpf(k) * mp.mpf(float(top))

        def moment(j, about=0):
            return mp.quad(
                lambda y: (y - about) ** j * mp.exp(fall * y - k * y * y / 2),
                points,
            )

        reach = max(abs(t.min()), abs(t.max()))
        points = [
            mp.mpf(float(v))
            for v in np.linspace(-1.5 * reach, 1.5 * reach, 25)
            if low - top < v < high - top
        ]
        points = [
            *([mp.mpf(low) - mp.mpf(float(top))] if low > -inf else []),
            *points,
            *([mp.mpf(high) - mp.mpf(float(top))] if high < inf else []),
        ]
        points = [v for v in points if abs(v) <= 1.6 * reach]
        size = moment(0)
        assert law.log[0, 0] == pytest.approx(
            float(mp.log(size)), abs=1e-14, rel=1e-14
        )
        mean = moment(1) / size
        spread = mp.sqrt(moment(2, mean) / size)
        assert abs(float((np.sum(w * t) - mean) / spread)) < 1e-12
        for j in (2, 4, 8):
            exact = float(moment(j, mean) / size)
            got = np.sum(w * (t - np.sum(w * t)) ** j)
            assert got == pytest.approx(exact, rel=1e-8)


@needs_trust
@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("seed", range(8))
def test_a_fit_to_truncated_data_is_proven(name, seed):
    data = _sample(name, seed)
    model = _fitted(name, data)
    found = model.maximum_check()
    assert found.status == "proven" and 0 <= found.gap <= 1e-6
    # (a proof that fits nothing would hold of a worse answer too)
    curve = _curve(name, data)
    b, _ = oc.member_at(curve, model.params)
    assert cc.prove_normal(curve, -model.neg_ll(), b).gap is not None
    assert cc.prove_normal(curve, -model.neg_ll() - 1e-3, b).gap is None


@needs_trust
@pytest.mark.parametrize("args", [None, (3, 40, 2000), (5, 40, 5000)])
def test_the_highest_of_many_peaks_is_proven_and_the_others_are_not(args):
    data = THREE if args is None else _built(*args)
    model = _fitted("LogNormal", data)
    found = model.maximum_check()
    assert found.status == "proven" and found.maximum_exists is True
    assert found.theorem == THEOREMS
    curve = _curve("LogNormal", data)
    assert len(model.other_peaks) >= 2
    for peak in model.other_peaks:
        b, a = oc.member_at(curve, peak.params)
        level = float(oc.likelihood(curve, b, a)[0])
        assert cc.prove_normal(curve, level, b, most=20_000).gap is None


@needs_trust
def test_the_work_is_by_the_different_stretches():
    # Failures seen through one window are one stretch, however many
    rng = np.random.default_rng(2390)
    x = rng.normal(20.0, 3.0, 4000)
    x = np.append(x[(x > 15) & (x < 23)], 23.0)
    c = np.append(np.zeros(len(x) - 1, dtype=int), 1)
    data = {"x": x, "c": c, "tl": np.full(len(x), 15.0)}
    data["tr"] = np.where(c == 1, inf, 24.0)
    curve = _curve("Normal", data)
    assert len(nc.side_of(curve).rows.stretches.n) == 3
    model = _fitted("Normal", data)
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    b, _ = oc.member_at(curve, model.params)
    proof = cc.prove_normal(curve, -model.neg_ll(), b, most=1_100)
    assert proof.gap is None and "work" in proof.why


@needs_trust
def test_the_fit_is_scale_free():
    data = _sample("Normal", 1)
    gaps = []
    for unit in (1.0, 1e-9, 1e9):
        moved = {
            key: value if key == "c" else np.asarray(value) * unit
            for key, value in data.items()
        }
        found = _fitted("Normal", moved).maximum_check()
        assert found.status == "proven"
        gaps.append(found.gap)
    assert max(gaps) <= 1e-6


def test_no_end_is_shown_where_one_age_explains_every_row():
    data = {"x": [3.0, 3.0, 3.0], "c": [-1, 1, 0], "tl": [1.0, 2.0, 1.0]}
    data["tr"] = [9.0, 9.0, 8.0]
    curve = _curve("Normal", data)
    assert np.all(np.isinf(nc.beyond(curve, np.array([10.0, 1e4]))))


def test_a_concave_function_is_below_its_top():
    for at in (-3.0, 0.0, 0.123, 5.0):
        top = nc._concave_top(lambda c: -np.abs(c - at) ** 1.5, 0.0, 1.0)
        exact = -(max(0.0 - at, at - 1.0, 0.0) ** 1.5)
        assert exact <= top <= exact + 1e-6


def test_nothing_is_proven_where_numpy_is_off(monkeypatch):
    monkeypatch.setattr(cc, "trusted", lambda: False)
    curve = _curve("Normal", _sample("Normal", 1))
    proof = cc.prove_normal(curve, 0.0, 1.0)
    assert proof.gap is None and "numpy" in proof.why


@needs_trust
@pytest.mark.parametrize("name", LAWS)
def test_a_fit_next_to_a_spike_is_not_called_the_best(name):
    """Every row meets at 2.2, and the spike there is more likely than any
    member, by less than the ceiling tells."""
    first = 0.0 if name == "LogNormal" else -inf
    rows = {
        "x": [[2.2, 2.2], [2.2, 2.2], [2.2, 3.4], [2.2, 2.2]],
        "c": [-1, 1, 2, -1],
        "n": [1, 5, 2, 1],
        "tl": [1.5, 1.45, 0.45, first],
        "tr": [inf, inf, 6.2, inf],
    }
    dist = getattr(sp, name)
    with pytest.warns(UserWarning, match="No finite maximum: every obs"):
        model = dist.fit(**rows)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is not True and model.maximum_gap is None
    fit = (dist, model.surv_data, model.params)
    proof = cc.ceiling_above(*fit, model.neg_ll(), 60_000)
    assert proof.gap is not None and proof.gap < 1e-6
    assert not cc.is_there_a_best(*fit, proof)


@needs_trust
@pytest.mark.parametrize(
    "name, rows",
    [
        (
            "Normal",
            {
                "x": [[4.98, 5.74], [4.98, 4.98], [4.98, 4.98]],
                "c": [2, 1, -1],
                "n": [5, 2, 5],
                "tl": [0.83, 1.43, 1.0],
                "tr": [8.84, 6.56, 5.35],
            },
        ),
        (
            "LogNormal",
            {
                "x": [[3.77, 3.77], [0.83, 3.77], [3.77, 3.77]],
                "c": [-1, 2, 1],
                "n": [1, 2, 5],
                "tl": [1.06, 0.34, 0.4],
                "tr": [inf, 5.5, 6.55],
            },
        ),
    ],
)
def test_a_fit_above_the_spike_is_the_best(name, rows):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = getattr(sp, name).fit(**rows)
    assert model.maximum == "verified" and model.maximum_exists is True
    limit = best_limit(getattr(sp, name), model.surv_data)
    assert limit.kind == "one age"
    assert limit.log_likelihood < -model.neg_ll() - 0.1


CEILING = "proofs/counting_peaks: Theorems 13, 14 and 15"
WINDOWS = "proofs/normal_direct_any: Theorem 1"


@pytest.mark.parametrize("law", ["Normal", "LogNormal"])
@pytest.mark.parametrize(
    "c, window, named",
    [
        ([0, 0, 0, 0, 0, 0], {"tl": 3}, WINDOWS),
        ([0, 0, 0, 0, 0, 0], {"tl": 3, "tr": 30}, WINDOWS),
        ([0, 0, 1, 0, 0, 1], {"tl": 3}, ""),
        ([0, 0, 1, 0, 0, 1], {"tr": 30}, CEILING),
        ([0, -1, 1, 0, 0, 1], {"tl": 3}, CEILING),
    ],
)
def test_the_ceiling_is_named_only_where_it_was_worked_out(
    law, c, window, named
):
    """Failures alone have a concave likelihood and are solved directly, and
    with units still running after a late entry it has one peak: each is a
    proof of its own."""
    x = [4.0, 6.5, 8.0, 9.0, 11.0, 13.0]
    model = getattr(sp, law).fit(x, c, **window)
    assert model.maximum == "verified"
    assert model.maximum_check().theorem == named
