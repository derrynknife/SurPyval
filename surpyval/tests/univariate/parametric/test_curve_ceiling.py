"""The ceiling on the one curve of peaks (``fitters/_curve_ceiling``, #2390),
by the theorems of ``docs/proofs/counting_peaks.rst``."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.tests.univariate.parametric.test_every_peak import THREE, _built
from surpyval.univariate.parametric._existence import curve_check
from surpyval.univariate.parametric.fitters import _curve_ceiling as cc
from surpyval.univariate.parametric.fitters import _one_curve as oc
from surpyval.univariate.parametric.fitters._truncated_maximum import (
    best_limit,
)
from surpyval.utils.enclosures import Iv, trusted

mp = pytest.importorskip("mpmath")

inf = np.inf
LAWS = ["Weibull", "Gumbel", "GumbelLEV", "Gompertz"]

pytestmark = pytest.mark.skipif(
    not trusted(), reason="numpy is less exact here than a proof needs"
)


def _sample(name, seed):
    """Rows of every kind in windows of every kind; a quarter of the samples
    are failures alone, all truncated at one age."""
    rng = np.random.default_rng([2390, 5, seed])
    n, many = int(rng.integers(6, 40)), 160
    if name in ("Weibull", "Gompertz"):
        x = 10 * rng.weibull(rng.choice([0.7, 1.5, 4]), many) + 0.01
    else:
        x = rng.normal(size=many) * rng.choice([1, 5]) + rng.choice([0, 20])
    low = np.quantile(x, rng.uniform(0, 0.5, many))
    high = np.quantile(x, rng.uniform(0.5, 1, many))
    tl = np.where(rng.random(many) < 0.5, low, -inf)
    tr = np.where(rng.random(many) < 0.6, high, inf)
    if seed % 4 == 0:
        tr[:] = np.quantile(x, 0.7)
    seen = (x > tl) & (x < tr)
    x, tl, tr = x[seen][:n], tl[seen][:n], tr[seen][:n]
    c = np.zeros(len(x), dtype=int)
    if seed % 4:
        shares = [[0.6, 0.4, 0, 0], [0.2, 0.3, 0.3, 0.2], [0, 0.5, 0.5, 0]]
        c = rng.choice([0, 1, -1, 2], len(x), p=shares[seed % 4 - 1])
    wide = 0.3 * np.std(x) * np.abs(rng.normal(size=len(x)))
    left = np.maximum(x - wide, np.where(tl > -inf, tl, x - wide))
    right = np.minimum(x + wide, tr)
    if name in ("Weibull", "Gompertz"):
        left = np.maximum(left, 1e-3)
    c = np.where((c == 2) & (left >= right), 0, c)
    x = np.where((c == 2)[:, None], np.c_[left, right], np.c_[x, x])
    return {"x": x, "c": c, "tl": tl, "tr": tr}


def _curve(name, data):
    return oc.curve_of(getattr(sp, name), sp.SurpyvalData(**data))


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("seed", range(8))
def test_nothing_on_a_strip_is_above_its_ceiling(name, seed):
    curve = _curve(name, _sample(name, seed))
    rng = np.random.default_rng([2390, 6, seed])
    for sign in (1, -1) if name == "Gompertz" else (1,):
        side = cc.side_of(curve, sign)
        lo = np.exp(rng.uniform(np.log(0.02), np.log(200.0), 24))
        hi = lo * (1.0 + np.exp(rng.uniform(np.log(1e-4), np.log(0.5), 24)))
        top = cc.over_strips(side, lo, hi)
        best = np.max(
            [
                oc.follow(curve, sign * (lo + share * (hi - lo))).value
                for share in np.linspace(0, 1, 11)
            ],
            axis=0,
        )
        assert np.all(top >= best)
        # and it is close where the strip is short: as the cube of its length
        short = hi < 1.002 * lo
        assert np.all((top - best)[short] < 1e-3 * np.sum(curve.n))


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("seed", range(4))
def test_nothing_beyond_an_end_is_above_its_bound(name, seed):
    curve = _curve(name, _sample(name, seed))
    side = cc.side_of(curve)
    shown = 0
    for b in (6.0, 60.0, 900.0):
        bounds = [(cc.ceiling_from(side, b), np.geomspace(b, 300 * b, 40))]
        if name == "Gompertz":
            low = cc._falling(cc.side_of(curve, -1), b)
            bounds.append((low, -np.geomspace(b, 300 * b, 40)))
        else:
            v = 3.0 / b
            bounds.append(
                (cc.ceiling_to(side, v), np.geomspace(1e-7 * v, v, 40))
            )
        for bound, at in bounds:
            shown += np.isfinite(bound)
            assert bound >= np.max(oc.follow(curve, at).value)
    assert shown >= 3


def test_what_a_better_k_adds_is_by_the_curvature_in_k():
    # against 40 digits: -x^2 times the second derivative in x = k / k0
    curve = _curve("Weibull", _sample("Weibull", 2))
    side, b, c = cc.side_of(curve), 2.0, 0.3
    kinds = (side.before, side.across, side.window)
    at = [cc.known_at(one, np.array([[b]])) for one in kinds]
    sizes = [cc.sizes_of(one.log + Iv(np.array([[c]]))) for one in at]
    for far in (1e-3, 0.3, 1.0, 5.0):
        least = cc._bend_in_k(side, sizes, np.array([far]))[0]
        with mp.workdps(40):
            _, v1, v2 = ([mp.mpf(float(v)) for v in z.mid[0]] for z in sizes)

            def value(x):
                total = mp.mpf(0)
                for i, n in enumerate(curve.n):
                    part = mp.mpf(0)
                    if side.exact[i]:
                        part += mp.log(x)
                    if side.across.there[i]:
                        part += mp.log(-mp.expm1(-x * v1[i]))
                    if side.window.there[i]:
                        part -= mp.log(-mp.expm1(-x * v2[i]))
                    total += float(n) * part
                return total

            for x in (max(1 - 0.999 * far, 1e-3), 0.8, 1.0, 1 + far):
                if abs(x - 1) > far:
                    continue
                bend = -mp.diff(value, mp.mpf(x), 2)
                assert float(bend) >= least * (1 - 1e-9) - 1e-9
        if far == 1e-3:
            with mp.workdps(40):
                assert least == pytest.approx(
                    float(-mp.diff(value, mp.mpf(1), 2)), rel=0.05
                )


def test_chi_between_its_two_numbers():
    v = np.array([0.0, 1e-12, 1e-3, 0.0999, 0.1001, 1.0, 7.0, 60.0, 900.0])
    low, high = cc._chi(v)
    with mp.workdps(50):
        for x, a, b in zip(v, low, high):
            y = mp.mpf(float(x)) / 2
            exact = 1 - (y / mp.sinh(y)) ** 2 if x else mp.mpf(0)
            assert mp.mpf(float(a)) <= exact <= mp.mpf(float(b))
            assert float(b - a) <= 1e-3 * float(exact) + 1e-300


@pytest.mark.parametrize("name", LAWS)
@pytest.mark.parametrize("seed", range(6))
def test_a_fit_to_truncated_data_is_proven(name, seed):
    dist, data = getattr(sp, name), _sample(name, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = dist.fit(**data)
    # (at the fit, but for some whose two signs of the slope are more work)
    assert model.maximum == "verified" or name == "Gompertz"
    found = model.maximum_check()
    assert found.status == "proven" and 0 <= found.gap <= 1e-6
    # (a proof that fits nothing would hold of a worse answer too)
    curve = _curve(name, data)
    b, _ = oc.member_at(curve, model.params)
    assert cc.prove(curve, -model.neg_ll() - 1e-3, b).gap is None


@pytest.mark.parametrize("args", [None, (3, 40, 2000), (7, 20, 9000)])
def test_the_highest_of_many_peaks_is_proven_and_the_others_are_not(args):
    data = THREE if args is None else _built(*args)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(**data)
    assert model.maximum == "verified"
    found = model.maximum_check()
    assert found.status == "proven" and found.maximum_exists is True
    assert 0 <= found.gap <= 1e-6
    assert found.theorem == "proofs/counting_peaks: Theorems 10a, 10b and 11"
    curve = _curve("Weibull", data)
    for peak in model.other_peaks:
        b, log_k = oc.member_at(curve, peak.params)
        level = float(oc.likelihood(curve, b, log_k)[0])
        assert cc.prove(curve, level, b, most=20_000).gap is None


def test_no_proof_where_there_is_no_best():
    # Failures whose power law in the windows is the best of all
    x = np.array([5.0, 6.0, 7.0, 7.5, 8.0, 8.2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Gompertz.fit(x, tr=8.3)
    curve = _curve("Gompertz", {"x": x, "tr": np.full(6, 8.3)})
    if model.maximum == "no finite maximum":
        for b in (0.1, 1.0, 10.0):
            level = float(np.max(oc.follow(curve, [b]).value))
            assert cc.prove(curve, level, b, most=20_000).gap is None


@pytest.mark.parametrize("seed", [108, 120, 132])
def test_a_gompertz_far_out_where_no_rate_is_best(seed):
    # Steep falling hazards, of failures alone: the strips are few there, as
    # the line holds the largest hazard and not the rate
    data = _sample("Gompertz", seed)
    curve = _curve("Gompertz", data)
    model = sp.Gompertz.fit(**data)
    b, _ = oc.member_at(curve, model.params)
    proof = cc.prove(curve, -model.neg_ll(), b, most=12_000)
    assert proof.gap is not None and proof.gap <= 1e-6


def test_a_fit_on_its_way_to_a_limit_is_not_called_proven():
    data = _sample("Weibull", 112)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(**data)
    assert model.maximum == "no finite maximum"
    # (the slower proof shows that no member is the best)
    assert model.maximum_check().status == "none"


def test_the_work_is_limited_and_more_is_done_on_request():
    rng = np.random.default_rng(2390)
    x = 10 * rng.weibull(1.5, 500)
    x = x[x < 12][:300]
    model = sp.Weibull.fit(x, tr=12.0)
    assert model.maximum == "not proven" and model.maximum_gap is None
    found = model.maximum_check()
    assert found.status == "proven" and 0 <= found.gap <= 1e-6
    # (that there is a best one is known by other means)
    assert found.maximum_exists is True
    assert "Theorems 10a, 10b and 11" in found.theorem
    curve = _curve("Weibull", {"x": x, "tr": np.full(300, 12.0)})
    proof = cc.prove(curve, -model.neg_ll(), 2.0, most=13_000)
    assert proof.gap is None and "work" in proof.why


@pytest.mark.parametrize("w", [0.25, 8.0])
def test_the_gap_is_in_the_units_of_the_weights(w):
    data = _sample("Weibull", 1)
    n = len(data["c"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sp.Weibull.fit(**data)
        weighted = sp.Weibull.fit(**data, w=np.full(n, w))
    assert weighted.maximum == "verified"
    assert weighted.maximum_gap <= 1e-6 * w
    assert weighted.maximum_gap == pytest.approx(
        w * model.maximum_gap, abs=2e-7 * w
    )


def test_nothing_is_proven_where_numpy_is_off(monkeypatch):
    monkeypatch.setattr(cc, "trusted", lambda: False)
    model = sp.Weibull.fit([1.0, 2, 3, 4, 6], tr=30)
    assert model.maximum == "not proven"


@pytest.mark.parametrize("name", [*LAWS, "Normal", "LogNormal"])
def test_a_member_there_and_back(name):
    curve = _curve(
        name,
        (
            _sample(name, 1)
            if name in LAWS
            else {"x": [1.0, 2, 3, 5], "tr": np.full(4, 9.0)}
        ),
    )
    for b, second in ((0.4, -1.0), (3.0, 0.7), (40.0, 2.0)):
        back = oc.member_at(curve, oc.params_at(curve, b, second))
        np.testing.assert_allclose(back, (b, second), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize(
    "n, name, proven",
    [
        (100, "Weibull", True),
        (100, "Gumbel", True),
        (60, "Gompertz", True),
        (150, "Weibull", False),
        (100, "Gompertz", False),
    ],
)
def test_a_fit_proves_all_or_does_not_begin(monkeypatch, n, name, proven):
    """Ordinary samples, half entered late, all truncated at one age: which
    are proven is known from their rows, and no work is done for the rest."""
    steps = []
    real = cc.over_strips
    monkeypatch.setattr(
        cc, "over_strips", lambda *a: steps.append(1) or real(*a)
    )
    for seed in range(4):
        rng = np.random.default_rng([2390, 11, seed])
        age, entry = 10 * rng.weibull(1.5, 4 * n), rng.uniform(0, 8, 4 * n)
        entry = np.where(rng.random(4 * n) < 0.5, entry, 0.0)
        seen = age > entry
        x, tl = np.minimum(age[seen][:n], 15.0), entry[seen][:n]
        tl = np.where((name == "Gumbel") & (tl == 0), -inf, tl)
        c = (x == 15.0).astype(int)
        steps.clear()
        model = getattr(sp, name).fit(x, c=c, tl=tl, tr=30.0)
        assert (model.maximum == "verified") is proven
        assert bool(steps) is proven


def test_no_long_search_for_an_end_that_a_limit_is_above(monkeypatch):
    """A Gompertz whose likelihood is higher in a limit than at the fit: the
    ceiling for steep falling hazards falls to that limit and no further, and
    is not asked for again and again."""
    asked = []
    real = cc._falling
    monkeypatch.setattr(
        cc, "_falling", lambda side, b: asked.append(b) or real(side, b)
    )
    with pytest.warns(UserWarning, match="local maximum"):
        sp.Gompertz.fit(
            [5.93462, 8.51705, 13.82631],
            c=[-1, 1, -1],
            n=[1, 5, 2],
            tl=[0, 0, 2.75767],
            tr=[inf, inf, 94.4956],
        )
    assert 1 < len(asked) < 12


#: Every row allows the age at which the ranges touch: the likelihood rises
#: towards that of a spike there
@pytest.mark.parametrize(
    "law, rows",
    [
        (
            "Gumbel",
            {
                "x": [[1.5, 1.5], [1.5, 1.65], [1.5, 1.5], [1.5, 2.45]],
                "c": [-1, 2, -1, 2],
                "n": [2, 2, 20, 2],
                "tl": [0.3, -1.2, -inf, -1.45],
                "tr": [inf, 2.2, 2.15, 2.8],
            },
        ),
        (
            "GumbelLEV",
            {
                "x": [[-2.6, -2.6], [-4.55, -2.6]],
                "c": [1, 2],
                "n": [60, 60],
                "tl": [-3.6, -5],
                "tr": [-2, -0.2],
            },
        ),
    ],
)
def test_a_fit_next_to_a_limit_is_not_called_the_best(law, rows):
    """No member is higher than the fit by 1e-6, but none is the highest."""
    dist = getattr(sp, law)
    with pytest.warns(UserWarning, match="No finite maximum: every obs"):
        model = dist.fit(**rows)
    assert model.maximum == "no finite maximum"
    assert model.maximum_exists is not True and model.maximum_gap is None
    data = model.surv_data
    proof = cc.ceiling_above(dist, data, model.params, model.neg_ll(), 60_000)
    assert proof.gap is not None and proof.gap < 1e-6
    assert not cc.is_there_a_best(dist, data, model.params, proof)
    model.maximum = "not proven"
    answer = curve_check(model)
    assert answer.status == "not known"
    assert "not shown that a best answer exists" in answer.why


def test_a_fit_above_the_limit_is_the_best():
    """Ranges that touch at one age again, but a member is more likely than
    the spike."""
    rows = {
        "x": [
            [1.017739, 2.0],
            [2.0, 2.0],
            [2.0, 2.0],
            [1.791618, 2.0],
            [2.0, 2.994976],
        ],
        "c": [2, -1, 1, 2, 2],
        "n": [20, 60, 2, 60, 60],
        "tl": [0.108214, 0.76713, -inf, 1.420429, 1.436251],
        "tr": [inf, 2.700884, inf, inf, 3.840915],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sp.GumbelLEV.fit(**rows)
    assert model.maximum == "verified" and model.maximum_exists is True
    limit = best_limit(sp.GumbelLEV, model.surv_data)
    assert limit.kind == "one age"
    assert limit.log_likelihood < -model.neg_ll() - 1e-6


def test_a_gompertz_has_to_beat_the_limits_of_a_gumbel_and_its_own():
    data = sp.SurpyvalData([4, 7, 9, 12, 15], tl=1, tr=40)
    model = sp.Gompertz.fit(data)
    fit = (sp.Gompertz, data, model.params)
    proof = cc.ceiling_above(*fit, model.neg_ll(), 60_000)
    assert model.maximum == "verified"
    assert proof.falling < -model.neg_ll() and cc.is_there_a_best(*fit, proof)
    assert not cc.is_there_a_best(
        *fit, proof._replace(falling=-model.neg_ll())
    )
