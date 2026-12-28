"""Gompertz regressions whose first search took the rate to 0 under a hazard
that falls, and said "no finite maximum" of data that have a better answer."""

import warnings

import numpy as np
import pytest

import surpyval as sp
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
