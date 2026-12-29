# truncated.rst, Theorems 6 to 8: next to the limits, late entry, and failures through any windows

Read: READY at 380985808

Read:

The files are `TruncatedBest*.lean`. They use the rows, the laws and the limits of `TruncatedDefinitions.lean` and `TruncatedLimits*.lean` (note `truncated.md`). "Late" data are those of the page's Theorem 7: failures at known times and units
still running, each watched from a finite time, no upper limits. The families on the log of the age (Weibull, LogNormal, LogLogistic) are the laws on the logs, by `TruncatedPackage.lean`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 6 (a) | If the highest limit is that of a law `exp(-Hy)` and `D_+ > 0`, there is a highest point; and the mirror image. | all rows, the four laws | `best_beside_fall`, `best_beside_rise` | `TruncatedBestNear.lean` | |
| Theorem 6 (b) | The same next to the flat law, if `D_0(b) > 0` for some `b` that gives the units without a window their shares. | all rows | `best_beside_flat` | `TruncatedBestFlat.lean` | |
| Theorem 6 (c) | The same with only two-sided windows, if the mean squares over the windows are the greater. | two finite limits on every window | `best_beside_flat_square` | `TruncatedBestFlat.lean` | |
| Theorem 7 | For the Weibull, the LogNormal, the Gumbel and the Normal there is a highest point exactly if the failures' mean is later than the middle of the time watched, and no single time explains every row. | late | `late_best_iff` | `TruncatedBestLate.lean` | |
| Theorem 7, one point | For the Weibull and the Gumbel a point with both slopes 0 is above all others, also where some were watched from the start. | failures and running units, no upper limits | `forward_flat_best` | `TruncatedBestLate.lean` | |
| Theorem 7, from the start | Where some were watched from the start there is a highest point exactly if no single time explains every row. | the same, one of them from the start | `known_from_start_iff` | `TruncatedFour.lean` | |
| Theorem 7, the mirror image | The same turned round, for the Normal and the LogNormal; a failure may be at the end of its own window. | failures and units found failed, no lower limits, every window with an end | `early_best_iff` | `TruncatedBestLate.lean` | |
| Theorem 7, the mirror image for the GumbelLEV | It is the Gumbel of the ages turned round, with the page's other condition: the failures' mean is later than the earliest time watched. | the same | `lev_best_iff` with `gumbel_exists_late` and `gumbel_exists_start`, `gumbel_top_is_best` | `LateGumbel.lean` | |
| After Theorem 7a | For any of the four laws there is a highest point exactly if no single time explains every row and some member is as high as `d log(d / T) - d`. | late | `late_reaches_iff` | `TruncatedBestLate.lean` | |
| Before Theorem 7a | For the Logistic, the LogLogistic and the GumbelLEV `D > 0` is enough. | late, no single time explains every row | `tilt_enough` | `TruncatedBestHazards.lean` | |
| Theorem 7a | With one entry age: one peak at most for the Logistic and the LogLogistic, and a highest point exactly if `D > 0` and no single time explains every row. | late, one entry age | `logistic_best_iff_page`, `loglogistic_best_iff_page`, `logistic_top_best`, `loglogistic_top_best` | `LogisticEntry.lean` | |
| Theorem 7b | `D > 0` is not needed with two entry ages for the Logistic, nor with one for the GumbelLEV. | the page's two data sets | `logistic_beyond`, `largest_beyond` | `TruncatedBestBeyond.lean` | |
| Theorem 7c | With `D < 0` every member outside the page's `K` is below `B`, `K` is closed and bounded, and there is a highest point exactly if the highest value on `K` is at least `B`. | late, no single time explains every row, ages counted from the first entry | `compare_iff` | `TruncatedBestCompare.lean` | |
| Theorem 7d (a) | `D` is not 0 if all ages and weights are fractions. | late | `tie_never` | `TruncatedBestTie.lean` | |
| Theorem 7d (b) | With `D = 0`: a highest point if `C > 0`; and Theorem 7c with some other least `ω` if `C < 0`. | late, no single time explains every row; for `C < 0` the ages counted from the first entry | `tie_above`, `tie_below` | `TruncatedBestTie.lean` | |
| Theorem 7e | With two entry ages the LogLogistic can have two peaks: one with a shape below 3 and one with a shape above 3, both above `log 0.35`, and every member with the shape 3 is below that. | the page's data set | `logistic_two_peaks` | `TruncatedBestTwoPeaks.lean` | |
| Theorem 8, one point | For the Normal and the LogNormal a member with a slope of zero is a highest point, and there is no other highest point and no other member with a slope of zero. | failures at known times, any windows | `normal_windows_one` | `TruncatedBestWindows.lean` | |
| Theorem 8, `B = -∞` | If no law `exp(-Hy)` can be one in every window there is a highest point. | the same, no single time explains every row | `normal_windows_open` | `TruncatedBestWindows.lean` | |
| Theorem 8 | Else `B` is reached at some `H` above 0, below 0 or 0, and at any such `H` there is a highest point exactly if the sum of the squares is below that of the means of `y²` under `exp(-Hy)` cut to the windows. | the same | `normal_windows_best_iff`, `normal_windows_best_iff_at`; `limits_are_tilts`, `tilt_reached`, `balance` | `TruncatedBestWindows.lean`, `TruncatedBestTilt.lean` | |

Theorem 8a is in the `TruncatedLateNormal*.lean` files. Not in Lean, and said by the page to be not proven or not known: whether a shorter condition than Theorem 7c exists, the case `D = C = 0`, and how many peaks there can be with units
found failed or failed in a range.

## The definitions, beside the package

By a script with one fixed seed, small whole ages so that ties are common:

- `bestConstant` (`d log(d / T) - d`) beside `number_to_beat`: 325 late data sets, apart by 3e-16 of its size at most.
- `middle` and `failMean` beside `failures_came`: the same answer on 323 of them; the other 2 are ties, which the package leaves alone.
- `tilt` (`D`): wherever it was above 0.001 a search with the package's log-likelihood found a member above `B`, for the Logistic and the GumbelLEV (592 searches).
- The highest `tiltValue` over `H`, for failures in any windows, beside `number_to_beat`: 307 data sets, apart by 5e-15 of its size at most.
- The condition of Theorem 8 beside a search for a Normal above the limit: the same answer on 303 of these; on 4 the two sums are within 0.3 of each other and were not searched. In 31 more, with windows open both ways, the package's limit is minus infinity, as in `normal_windows_open`.
- `twoAges` (Theorem 7e): the log-likelihood at five members beside the package's for the LogLogistic, apart by the sum of the logs of the ages, as it should be: Lean has the density on the logs.

## On the page

No statement was found false. Theorem 7e no longer rests on a computation: at the shape 3 the likelihood is a function of one number, and 35 comparisons of fractions show that it is below 0.35 everywhere; with a member above that on each
side and Theorem 1 there is a peak on each side. The page says so now.

`TruncatedBestTilt.lean` (the laws `exp(-Hy)` in a window, one family for all signs of `H`) and `peak_beside` in `TruncatedBestTwoPeaks.lean` (a barrier between two peaks) could serve other pages.
