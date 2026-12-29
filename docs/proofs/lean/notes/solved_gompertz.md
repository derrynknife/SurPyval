# `solved_gompertz.rst` in Lean

`gompLogLik rows b k` (`GompertzRows.lean`) is the log-likelihood of a Gompertz with the hazard `k e ^ (b y)`, for any shape `b`, below 0, 0 or above. `gHighest rows b` is the page's `ℓ*(b)`: the least upper bound over all
rates `k > 0`, the limit as the rate goes to 0 included. `Apart` is (D), as on the first page. `gValues rows` is the set of all values of the log-likelihood, and `L` its least upper bound.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 (a) | At every shape the log-likelihood is strictly concave in the rate, so one rate at most is best. | Rows of every kind in every window, with (D), any weights; any shape | `gomp_strict`; with the rate 0 `gomp_bends_down` | `SolvedGompertzCurve.lean` | |
| Lemma 1 (b) | On a closed stretch of shapes, 0 in it or not, the highest value at each shape stays within `C h ^ 2 / 2` of its tangent, and so each piece has a ceiling that is too high by `C h ^ 2` at most. | the same | `gomp_near_tangent`, `gomp_ceiling`; the best rates: `gomp_rate_between` | the same | |
| Lemma 1 (c) | With an exact failure in a window without an end, Lemma 1 (b) holds with the page's `h₀` and `C`, on the whole line. | the same, all finite ends within 1/2 of one age (`GScaled`) | `gomp_numbers_near_tangent` | `SolvedGompertzNumbers.lean` | |
| Lemma 1 (d), Lemma 3 of the first page | The value at a rate of 0 is a limit of the likelihood, so not above the best limit; with a slope of at most `g` there the highest value is above it by at most `g ^ 2 / (2 μ)`. | every failure in a window that ends | `gomp_limit_at_zero`, `gomp_limit_not_above`, `gomp_rate_zero_ceiling`, `gomp_slope_at_zero` | `SolvedGompertzRate.lean` | that the page on windows has this limit in its `B^∞`: `V` is any number that no such limit is above |
| Lemma 1 (d), Lemma 4 of the first page | Each row known to have failed adds at least the page's number to minus the second slope in the rate; a slope of `g` adds at most what the page says; and a sum of steps. | Any legal rows, any weights | `gomp_row_bend_least`, `gomp_better_rate_adds`, `gomp_steps_gain` | the same | |
| "What the pieces of the package ask for" | The mean rises with the shape on the whole line, the variance falls with its size; turned round, a shape is its negative. | any stretch of ages | `ageTilt_mono`, `ageSpread_anti`, `ageTilt_turn`, `ageSpread_turn` | `GompertzStrip.lean` | |
| The same, the ceilings of the pieces | The ceilings that the package works out for a piece are above the curve and serve Theorem 1. | As Lemma 1 (b) | `gPieceCeiling_above`, `gPieceCeiling_serves` | `SolvedGompertzPieces.lean` | the rounding, and which line the program takes: `gPieceCeiling` is the least number over all of them |
| "The two ends", large `b` | From a shape `B > 0` on a ceiling holds that tends to no more than the curve's own upper limit. | As Lemma 1 (b) | `gHighest_rising` (it is a Weibull on the ages `e ^ y`), then `upper_above`, `upper_tends`; put together in `gomp_ceilings` | `SolvedGompertzRight.lean`, `SolvedManyPeaksFar.lean` | |
| Lemma 2 | For every age `c` and every `B > 0` with `B d ≥ 1`, `E₂(B)` is above the curve at all shapes up to `-B`; and it tends to `R`, or to minus infinity where `R` is ruled out. | Rows of every kind in every window | `down_above`, `down_tends` | `SolvedGompertzDown.lean` | the least of the ceilings over all `c` is taken (`downCeiling`); the package tries a few |
| Theorem 1 | The method stops for every `ε > 0`, and then `L - ε ≤ H ≤ L`, and no Gompertz is above `H + ε`. | As Lemma 1 (b); any number `best` for `B^∞` with `R ≤ best ≤ L`; any ceilings of the pieces that do what the page says (`GPieceCeiling`), which those of Lemma 1 and those of the package do | `gomp_right`, `gomp_ends`, `gomp_bounded`, `gomp_second_order_serves`; for any curve on the line `line_method_right`, `line_method_ends` | `SolvedGompertzRight.lean`, `SolvedGompertzMethod.lean` | that `B^∞` of the page on windows is such a number is that page's Theorem 16 (a) |
| Theorem 2, the looks | Theorem 2 (a) and (b) of the first page. | As Lemma 1 (b), any stretch of the line with a best shape inside | `gomp_looks`, `gomp_looks_peaks`; with an `h₀`, `halved_looks`, `halved_looks_peaks` for any curve | `SolvedGompertzLooks.lean`, `SolvedManyPeaksLooks.lean` | |
| Theorem 2, where the best shape is | Theorem 3 (a) of the first page. | the same | `line_best_shape_left`, `gomp_left_near_best` | `SolvedGompertzLooks.lean` | with the package's own ceilings it needs `L > B^∞`, as on the first page |
| Theorem 2, the stretches about the best shapes | Theorem 3 (b) and (c) of the first page. | the same, a best rate above 0 and a second slope below 0 at each best shape | `gomp_tops` (with `GAlone`), `gomp_newton`; `off_by_slope`, `newton_arrives`, `same_height` for any curve | `SolvedGompertzTops.lean`, `SolvedManyPeaksNewton.lean` | |
| Theorem 18 (a) to (c) of the counting page, "for every `b`" (in the proof of Theorem 2) | The rate is near, the two ranges hold the slopes, and a strip of the third kind has one peak or none, by the signs at its ends. | Rows of every kind, (D), any stretch of the line | `g_rate_near`, `g_slope_in_range`, `g_bend_in_range`, `g_third_is_curved`, `g_peaks_on_strip`; `g_ranges_shrink`, `g_second_near`, `g_third_near` | `SolvedGompertzKinds.lean`, `SolvedGompertzStrips.lean`, `SolvedGompertzRanges.lean` | the count over a whole row of strips: the page claims none |
| "Whether there is a best answer", `R = 0` | Every Gompertz has a log-likelihood below 0, `L = 0`, and none is best. | Rows of every kind in every window, with (D) | `gomp_none_if_entry` | `SolvedGompertzNone.lean` | the other sentences of that part are Theorem 16 of the page on windows |

## How the proofs go

- At one shape a Gompertz is a Weibull with the shape 1, on the hazards that each unit saw (`flat`, `gTwo_flat`). So what the first page says of the rate alone is taken from there, for every sign of `b`.
- What is about the shape is proven again with `ageSize`, `ageTilt` and `ageSpread` (`GompertzStrip.lean`) in the place of `hazSize`, `ageMean` and `ageVar`. These have all derivatives at 0 as well (`ageSize_smooth`), so 0 is a shape like any
  other: no proof cuts the line there. The package does, for the ranges of the variance.
- The page moves the ages so that all are within 1/2 of 0. In Lean they stay, as the ages at which a unit is watched are not below 0; the line on which the rate moves goes through the middle age `c` instead (`GScaled`, `-c` for the page's 0).

## What is not here

- The rounding (the page's last part): that is of the program.
- `X(b)`, the second limit, is named on the page with the page on windows as its source. Nothing of the page's own proofs uses more of it than Lemma 1 (d) does.

## Found on the way

Nothing false was found, and no condition was missing. The constants in Lemma 1 (c) have room: `γ < 1` is enough for them, and the bend at a held line is at most `1.06 N_F`, where the page's `2.4 N_F` is used.
