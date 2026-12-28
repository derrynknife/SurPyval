"""Gompertz regressions whose first search took the rate to 0 under a hazard
that falls, and said "no finite maximum" of data that have a better answer."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import _fit_skeleton as skeleton
from surpyval.univariate.regression._far_start import constant_hazard
from surpyval.univariate.regression.kinds import PROPORTIONAL_HAZARD


def _numbers(text):
    return np.array(text.split(), dtype=float)


#: Ages of 1,000 to 100,000, seen in windows, some found failed.
WINDOWS = {
    "x": _numbers("""
36223 4032 22257 10416 7066 3565 3488 31795 8822 25697 4346 22215 5654
18701 28177 97823 37939 2844 1352 7302
"""),
    "Z": _numbers("""
1.2 -0.86 0.56 -0.17 -0.57 -0.76 -0.28 1.16 -0.26 1.7 -1 0.6 -0.08
0.46 0.8 2.06 1.24 -1.07 -1.8 -0.09
"""),
    "c": _numbers("""
-1 -1 0 -1 0 0 0 -1 0 0 0 0 0 0 -1 0 0 0 0 0
"""),
    "tl": _numbers("""
29691.5 3408.2 9555.4 6931.3 6017 2284 2335.9 24748.5 5253.9 7163.8
2610.8 10999.2 4827.4 14285.3 8473.4 24469.2 12474.5 2230.7 348.4
4811.1
"""),
    "tr": 99381.602,
    "w": _numbers("""
0.58 0.29 1.45 1.53 1.53 0.97 1.45 1.68 1.45 2.82 0.68 1.88 0.35 2.81
0.79 0.84 2.09 2.6 1.76 2.43
"""),
}
#: 150 units inspected once, with a covariate of about 300 whose coefficient
#: is held at 0.3: the baseline's rate at 0 is 1e-47.
INSPECTED = {
    "x": _numbers("""
17.804 15.336 11.58 363.628 6.818 174.663 1.973
31.179 0.561 22.817 6.757 0.368 5.466 39.035
0.112 1.183 0.407 9.239 0.787
0.371 5.562 5.255 7.686 3.198 10.297 0.67 3.96 0.458 1.568
2.838 13.181 2.651 1.135 17.427 4.92 8.637
2.411 3.934 7.713 18.18 44.482
1.57 2.409 6.116 43.565 27.644 1.573 0.513 5.72 5.52 0.534
56.859 3.383 33.686 10.036 0.164 215.37 0.431 39.908
27.672 3.986 30.898 23.158 0.568
4.274 32.304 18.004 0.365 51.885 32.182 26.471
0.704 3.231 1.995 22.26 2.477 5.744 226.128 4.397 0.339
38.812 119.472 2.941 2.173 90.363 1.142
31.79 0.333 0.096 17.681 6.271 1.264 4.748
56.573 3.741 20.483 11.169 185.769 1.846
0.408 2.396 0.226 27.042 76.285 1.114 13.463
6.946 106.203 577.822 25.707 7.483 5.619 4.645 7.137
51.014 1.386 11.746 10.435 22.519 11.283
2.798 0.056 46.392 1.902 1.552 4.986 12.391
0.45 147.242 15.661 4.094 34.763 11.823 0.58
21.63 3.149 0.743 3.612 5.768
0.86 1.497 3.356 29.047 12.819 26.136 3.089
0.088 5.69 11.136 44.893
"""),
    "held": _numbers("""
322.4 309.8 315.8 337 293.8 306.4 326.6 330.8 296.4 291.8 285.4 247.4
271.2 310.2 318 265.8 285.2 317.8 248 304.2 316.8 292.4 275.8 277.8
316.4 295.8 316.8 283.4 298.6 271.6 305.4 270.8 273 309.4 291.2 310
311.8 291.2 275 315.2 311.2 332.8 295.2 299.8 311 315.6 284 283.4
298.4 309.6 270 319.8 294.2 307.8 300.6 275.6 318 310.6 317.4 322
318.6 293.4 303.4 309 303.4 316.2 315.2 344 318 317.8 328.4 269.6
291.6 295.4 304.8 275.4 315.2 327 324.4 276.6 310.2 315.2 309.8 296.4
309.2 294 301.2 281.6 272.8 322.2 283.4 278.6 268.4 338.2 303.2 280.4
296.4 316.2 299.8 310.2 292 277 288 317.8 312.8 290 295.2 321.2 355.2
334.4 306 289.8 277.4 298 323.6 292.2 300.6 327.4 323.2 310 321.8
335.4 313.2 293.8 258.4 295.2 295.6 289.6 340.8 312.8 323.6 322.8
295.4 256 303.4 312.4 261 286.6 328.6 290.4 332.2 293.6 302.4 302.4
296 295.6 283.2 298.6 295.8 300.2
"""),
    "Z": _numbers("""
293.4 334 314.6 312.4 299.6 276.8 270.2 301.6 284.4 307.8 293.4 342.2
298.6 296.4 286 279.4 296.2 301.6 341.2 310.8 260.8 318.2 288.6 288.8
288.2 272.8 283.2 309 331.4 269.2 280.2 298.6 308 288.8 314.6 307
308.8 323.2 300.6 263.6 280 310 314.4 293.2 327.8 323 297 303.6 277.4
309.2 275.4 291.6 323.8 250 300 287.8 326.4 292.2 291.4 303.6 290.4
282.6 312.8 288.2 337.6 264 311.2 303.8 312.6 341.6 298.2 262 313.2
300.2 266.4 284 300.4 335.4 317.4 287 312 288.8 287.6 278.6 296 294.2
258.4 293 265.2 344.6 279.2 312.4 303 284.6 300 324.8 309 324.6 297.6
301.2 314.6 318 245.8 334.4 323.6 285.2 312.4 299.6 348.6 286.8 317.6
314 265.8 273.2 296.4 296.8 298 320 315.4 283.4 335.2 239 332.2 296
277 294.6 318.2 313.8 282.4 305.8 288.8 333.2 293.8 274.2 287.2 302.4
310.6 299.4 304.4 310 308.2 305.4 268.6 329 312.8 289.4 247.2 310.2
256.4 296.6
"""),
    "c": _numbers("""
-1 -1 -1 1 -1 -1 1 -1 1 -1 1 1 -1 -1 -1 1 1 1 1 -1 -1 1 1 1 -1 -1 1 1
1 -1 1 1 -1 1 -1 -1 1 1 1 -1 -1 -1 -1 1 1 1 1 -1 1 -1 1 1 1 -1 1 -1 -1
1 -1 1 -1 1 1 1 1 -1 1 1 -1 1 1 1 1 1 1 1 1 1 -1 1 -1 -1 -1 1 -1 1 1 1
-1 1 1 -1 -1 1 -1 1 -1 1 1 -1 1 -1 -1 1 -1 1 -1 -1 -1 1 1 1 1 1 -1 -1
-1 -1 1 -1 -1 1 1 -1 -1 1 1 1 1 -1 -1 1 -1 1 -1 1 1 1 1 1 1 -1 1 1 -1
-1 1 -1 1 1
"""),
}


def _fit(fitter, x, **how):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        return fitter.fit(x, **how), [str(w.message) for w in caught]


@pytest.mark.parametrize("unit", [1.0, 1e-4])
def test_a_window_with_ages_in_any_unit(unit):
    # 0.36 had this answer, and so has a search from it. The rate at 0 comes
    # to the exponential law's likelihood, 7.9 lower, which is inside.
    d = WINDOWS
    how = {
        "Z": np.array(d["Z"])[:, None],
        "c": d["c"],
        "w": d["w"],
        "tl": np.array(d["tl"]) * unit,
        "tr": np.full(20, d["tr"] * unit),
    }
    x = np.array(d["x"]) * unit
    model, said = _fit(sp.AFT(sp.Gompertz), x, **how)
    level, _ = _fit(sp.AFT(sp.Exponential), x, **how)
    assert model.maximum in ("verified", "not proven", "proven")
    assert not any("No finite maximum" in one for one in said)
    assert model.neg_ll() < level.neg_ll() - 5
    again, _ = _fit(sp.AFT(sp.Gompertz), x, init=model.params, **how)
    assert model.neg_ll() == pytest.approx(again.neg_ll(), abs=1e-7)


def test_a_coefficient_that_is_held_with_a_covariate_far_from_0():
    d = INSPECTED
    Z = np.column_stack([d["held"], d["Z"]])
    held = {"coef_0": 0.3}
    model, said = _fit(sp.PH(sp.Gompertz), d["x"], Z=Z, c=d["c"], fixed=held)
    assert model.maximum in ("verified", "not proven", "proven") and not said
    assert model.neg_ll() == pytest.approx(590.225847, abs=1e-6)
    assert model.params[2] == 0.3


@pytest.mark.parametrize("seed, best", [(4, 238.2352), (26, 394.82217)])
def test_inspected_units_with_a_held_coefficient(seed, best):
    # (0.36 said "no finite maximum" of these too, 10 and 27 lower)
    rng = np.random.default_rng(seed)
    Z = 300 + 20 * np.round(rng.normal(size=60), 1)
    x = np.round(10 * rng.weibull(0.8, 60) + 0.05, 2)
    c = rng.choice([1, -1], 60)
    model, said = _fit(
        sp.PH(sp.Gompertz), x, Z=Z[:, None], c=c, fixed={"coef_0": 0.3}
    )
    assert model.maximum in ("verified", "not proven", "proven") and not said
    assert model.neg_ll() == pytest.approx(best, abs=1e-4)


def test_the_start_next_to_the_exponential_law():
    x, Z = np.array([1.0, 2.0, 4.0, 8.0]), np.array([[0.0], [1], [0], [1]])
    data = sp.SurpyvalData(x, group_and_sort=False)
    data.Z = Z
    kind = PROPORTIONAL_HAZARD
    shape, rate, coef = constant_hazard(kind, sp.Gompertz, data, {})
    law = sp.ExponentialPH.fit(x, Z=Z)
    assert shape * 8.0 == pytest.approx(0.1)
    np.testing.assert_allclose([rate, coef], law.params, rtol=1e-6)
    held = constant_hazard(kind, sp.Gompertz, data, {"coef_0": 0.5})
    assert held[2] == 0.5
    # Not where the baseline itself is held, nor for another family
    assert constant_hazard(kind, sp.Gompertz, data, {"shape": 1.0}) is None
    assert constant_hazard(kind, sp.Weibull, data, {}) is None


def test_a_baseline_that_is_held_is_searched_again_from_its_end():
    # The units still running are those above a covariate's median. It ended
    # 19.4 lower, and said that there is no finite maximum.
    x = _numbers("""60594 639 63 3574 25105 21987 2188 32503 20166 1861 13244
    38865 1755 25182 32145 87170 21235 2195 1203 4712""")
    Z = _numbers("""0.37 -1.12 -0.31 0.82 0.09 -0.09 1.53 -1.51 -0.5 0.13
    -0.47 -0.91 -0.29 0.8 -1.3 -2.3 -0.51 2.24 2.29 0.76""")
    c = _numbers("1 0 0 1 1 1 1 0 0 1 0 0 0 1 0 0 0 1 1 1")
    model, said = _fit(
        sp.PO(sp.Gompertz), x, Z=Z[:, None], c=c, fixed={"rate": 1.5}
    )
    assert model.neg_ll() == pytest.approx(5362.76336, abs=1e-4)
    assert not any("No finite maximum" in one for one in said)


#: Rows in windows, with a covariate of about 300, whose first search runs off
#: and whose second goes higher, to a baseline that no float has at Z = 0.
FAR = {
    "aft": {
        "x": _numbers("""
4.504 1.674 19.211 1.04 7.977 0.708 19.347 4.872 2.817 32.569 40.97 7.122
8.443 1.328 1.622 3.799 13.585 15.693 3.425 1.912 52.102 24.26 89.56 9.424
1.555 2.706 5.534 50.325 0.78 35.265 2.088 3.04 21.306 15.623 11.909 0.987
10.271 5.86 6.288 6.597 41.027 5.927 8.241 3.259 215.518 0.057 0.255
24.547 2.424 5.233
"""),
        "tl": _numbers("""
1.460787997 1.441274305 9.515880138 0.3460027129 4.050781056 0.4551397847
13.91781614 3.753370516 0.9226561418 24.60496178 26.15538676 2.246667361
5.645781349 1.133909934 0.7450737566 2.700613496 5.791456999 4.48507782
2.527388752 1.591761887 40.18182019 6.310309081 73.71865366 1.216494232
1.210203761 1.070360749 3.202722025 12.7712323 0.6903453207 24.269388
0.9304448225 1.939723925 13.67708805 6.513968796 6.152441547 0.8815233339
7.941522165 4.858423843 3.997453905 3.235415964 15.31231039 2.744695442
5.300665462 2.70474889 175.9812828 0.01859939089 0.04392316093 15.32676174
1.663894057 3.80506381
"""),
        "tr": _numbers("""
16.639 12.212 25.121 13.04 16.264 4.566 30.3 6.345 12.89 36.691 51.097
15.603 11.146 9.533 5.428 13.795 22.567 25.737 8.075 6.777 59.35 31.556
96.394 17.786 9.13 13.874 8.402 58.097 12.794 45.13 12.446 13.371 25.068
22.655 14.926 8.778 12.177 15.106 16.915 12.573 46.795 14.009 11.394 12.91
217.595 8.244 7.72 30.356 7.387 11.246
"""),
        "c": _numbers("""
0 0 1 0 1 1 0 0 0 0 1 1 0 1 1 0 1 1 0 0 0 1 0 1 1 0 0 0 0 0 1 1 1 0 0 0 1
1 1 1 0 0 1 0 0 1 1 1 1 1
"""),
        "n": _numbers("""
4 3 2 4 3 2 2 2 2 3 1 2 1 2 1 2 1 3 1 4 3 3 3 3 4 4 1 3 3 2 1 4 3 2 2 4 4
1 4 2 3 1 2 2 3 2 3 3 4 1
"""),
        "Z": _numbers("""
299 293.4 323.6 273.2 333.2 320.4 291.4 288 276.2 268.2 306.6 306.4 288.8
326.8 299.8 273.2 325.4 316.2 273.4 266 277.6 310.4 287.8 322.8 310 299
275.8 287.8 297.8 295.8 310.4 322.2 336.8 296.6 288.2 278.6 325 313.4
305.6 327.2 280.4 297.8 313.8 274 231.4 327.6 301.8 349.4 302.6 334.6
""").reshape(50, -1),
    },
    "ph": {
        "x": _numbers("""
0.945 6.124 2.907 0.726 55.054 2.761 8.22 22.502 2.021 3.928 0.909 8.221
0.138 0.054 3.72 2.14 81.612 2.554 29.448 8.042 3.05 5.026 17.239 8.512
1.751 13.988 23.856 6.627 5.879 0.404 16.45 3.973 0.116 97.829 2.873
35.384 93.414 2.75 22.584 3.193 34.154 8.188 4.214 8.44 1.265 1.18 100.734
5.211 5.162 4.268
"""),
        "tl": _numbers("""
0.849014811 0.8027741682 2.306194776 0.5184986811 12.30199412 0.6589815018
4.682188938 5.402390305 1.241535975 2.016283089 0.6896596696 5.192193704
0.107869434 0.03688046116 1.023544249 1.612947108 42.83896372 0.6690891413
26.46923469 5.728220163 2.593140058 3.888872908 7.27995068 1.585607567
1.160521195 2.423216199 3.013109917 3.259144001 2.435510978 0.3494081518
13.85586855 0.6125768513 0.02293531069 52.0283489 0.4439627467 10.46724036
83.42525725 1.558765489 3.241517749 0.7026774735 4.737318541 2.215368386
3.096325079 5.928063058 1.021885077 0.1566783258 20.02486512 3.549197794
1.59080912 2.336693335
"""),
        "tr": _numbers("""
8.57 12.481 5.897 9.659 56.438 7.639 17.224 30.756 7.4 11.744 2.204 16.667
2.907 7.887 12.324 3.806 85.68 10.619 35.416 12.884 9.799 14.448 23.039
13.261 5.539 23.703 30.918 7.756 14.396 7.525 19.846 8.696 8.787 104.245
6.017 45.23 98.109 9.878 28.432 4.457 42.212 14.465 7.017 15.175 3.542
2.527 107.782 7.86 11.384 6.547
"""),
        "c": _numbers("""
0 1 0 0 1 0 1 0 1 0 0 1 1 0 0 1 0 0 0 0 1 1 0 1 0 1 0 0 1 0 0 0 0 0 0 0 0
0 0 0 1 0 1 1 0 0 0 1 0 1
"""),
        "n": _numbers("""
1 2 2 1 1 3 1 2 4 1 4 2 2 4 3 4 3 1 2 3 1 3 4 2 4 4 3 1 1 4 1 3 1 4 4 1 1
1 1 4 1 2 3 3 1 3 4 1 4 1
"""),
        "Z": _numbers("""
256.8 298.4 260.8 290.2 290.2 346.2 306.4 316.4 285.8 333.2 298.8 301.6
311.2 325.8 294.6 282 304.2 294.8 293 276.2 316.4 306.2 277 321.8 297
304.2 323.6 287.8 327.4 304.4 297.8 287 324.2 291.8 320.4 291.2 238.4 294
279.6 310 317.4 307.4 285.6 250.2 277.2 278.4 312.4 319.2 308.6 253.6
274.4 298.2 290.8 284.2 311 327.4 302.6 303.2 281.2 302 308 294.4 302.8
298.6 311.4 274 296.8 326 279.8 319.4 309 329.2 272.4 283.8 312.8 320.4
290.8 305.2 292.8 295.4 297.8 299.4 294.4 298.8 273.2 292.2 301.2 315.4
331.6 283.8 293.8 277.2 288.2 272.4 294.8 297 309.2 308.2 326 330.4 287.6
291.6 281.4 297 307.2 311 279.6 282 326.4 289.6 304.4 293 317.8 287.4
315.4 294.4 266 292.6 326.2 301.2 312.6 314.2 293.2 292.2 320 257 287
270.8 283.6 310.4 313.2 300 272 292.2 280.4 263.6 321.2 293.4 349 266.4
325.6 293.2 315.2 319.2 300 280.6 309.4 278.8 295.2 274.4
""").reshape(50, -1),
    },
}


@pytest.mark.parametrize("name, best", [("aft", 185.68565), ("ph", 188.96490)])
def test_an_answer_that_cannot_be_written_down_is_not_gone_to(name, best):
    # The fit was refused with an error, where it had returned a model and a
    # warning.
    fitter = {"aft": sp.AFT, "ph": sp.PH}[name](sp.Gompertz)
    how = dict(FAR[name])
    model, said = _fit(fitter, how.pop("x"), **how)
    assert model.maximum == "no finite maximum"
    assert any("No finite maximum" in one for one in said)
    assert model.neg_ll() == pytest.approx(best, abs=1e-4)


@pytest.mark.parametrize("fails", ["start", "search", "model"])
def test_a_second_search_that_fails_leaves_the_first_fit(monkeypatch, fails):
    # In whatever step: the fit is then what it is without a second search.
    rng = np.random.default_rng(4)
    Z = 300 + 20 * np.round(rng.normal(size=60), 1)
    x = np.round(10 * rng.weibull(0.8, 60) + 0.05, 2)
    how = {
        "Z": Z[:, None],
        "c": rng.choice([1, -1], 60),
        "fixed": {"coef_0": 0.3},
    }
    built, seen = skeleton.assemble_regression_model, []

    def broken(*args, **kwargs):
        raise ValueError("no such start")

    def nowhere(*args, **kwargs):
        return np.full(3, np.nan)

    def assembled(*args, **kwargs):
        seen.append(1)
        if len(seen) == 1:
            raise ValueError("cannot be represented")
        return built(*args, **kwargs)

    if fails == "model":
        monkeypatch.setattr(skeleton, "assemble_regression_model", assembled)
    else:
        start = broken if fails == "start" else nowhere
        monkeypatch.setattr(skeleton, "constant_hazard", start)
    model, said = _fit(sp.PH(sp.Gompertz), x, **how)
    assert model.maximum == "no finite maximum"
    assert len(said) == 1 and said[0].startswith("No finite maximum")
    assert model.neg_ll() == pytest.approx(247.960, abs=1e-2)


def test_an_error_of_the_first_fit_is_still_its_own(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("cannot be represented")

    monkeypatch.setattr(skeleton, "assemble_regression_model", broken)
    with pytest.raises(ValueError, match="cannot be represented"):
        sp.PH(sp.Gompertz).fit([1.0, 2, 3, 5], Z=[[0.0], [1], [0], [1]])
