# logistic_peaks.rst in Lean

Read: READY at 66a03b64d

*The Peaks of a Logistic and a LogLogistic on Truncated Data.* All of the page's lemma and theorems are proven, for rows of every kind (failures at known ages, units still running, units found failed, ranges), each with any window or none, and any weights above 0.
The log-likelihood is that of the rows (`ageLik`, in `LogisticPeaksRows.lean`), and the names in the files are those of the page.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Equation (range) | The log of the chance of a stretch, with any ends, is the two `s` and `L`. | any stretch | `log_inStretch` | `LogisticPeaksRows` | – |
| Equation (whole) | The log-likelihood of the rows is the one written out. | all rows | `ageLik_eq` | `LogisticPeaksRows` | – |
| "So `V ≥ 0`, `C ≥ V` and `K ≥ 0`" | So it is for legal rows. | all rows | `wholeOf_fair` | `LogisticPeaksRows` | – |
| The place `y_*` | Ages measured from any place, with `a - b y_*` for `a`, give the same log-likelihood. | all rows | `ageLik_from` | `LogisticPeaksRows` | – |
| "for a LogLogistic `b = β`, `a = β log α`" | Its log-likelihood is that of the Logistic of the logs of the ages less a constant, and the peaks are the same. | all rows but a unit still running at the age 0, which adds 0 | `logisticPeaks_loglogistic`, `logisticPeaks_loglogistic_peak` | `LogisticPeaksLog` | – |
| Lemma 1 | A sum of `g / (m + e)^k` has no more zeros, each as often as it is one, than `g` has changes of sign. | any numbers | `logisticPeaks_zeros` | `LogisticPeaksZeros` | – |
| Equation (slope) | It is the slope in `a`. | all rows | `slope_eq`, `hasDeriv_ageLik` | `LogisticPeaksOneShape` | – |
| Theorem 1 (a) | At every `b` at most `S` zeros of the slope, or it is 0 everywhere, and at most `(S + 1) / 2` best `a`. | all rows | `logisticPeaks_slope_zeros`, `logisticPeaks_best_count`, `logisticPeaks_best_of_localMax` | `LogisticPeaksOneShape` | – |
| Theorem 1 (b) | With `S = 1`, first above 0, one best `a` with a strict rise and fall, or strictly monotone; so all peaks are on one curve. | all rows | `logisticPeaks_ridge`, `logisticPeaks_one_curve` | `LogisticPeaksOneShape` | – |
| Theorem 1 (c) | With `S = 0`, or `S = 1` first below 0, no peak. | all rows | `logisticPeaks_no_peak` | `LogisticPeaksOneShape` | – |
| Theorem 2 | For every `K` there are failures with late entry with `S = 2 K - 1` and `K` best `a` at `b = 1`. | the rows of the page, `n_i = 1, 2, 4, …` | `logisticPeaks_reached` | `LogisticPeaksReached` | – |
| Theorem 3 (a) | At a peak the slope in `a` is 0. | all rows | `logisticPeaks_peak_slope` | `LogisticPeaksOneShape` | – |
| Theorem 3 (b) | Where the slope is 0 and the second one below 0 the zeros are one analytic curve with the slope `-ℓ_ab / ℓ_aa`, and the peaks are those along it. | all rows | `logisticPeaks_curve` | `LogisticPeaksCurves` | – |
| "Where nothing is looked for" | Failures and units running seen from one age, and failures and units found failed seen to one age: a member at which the slope is 0, and so a peak, is above every other member. | these rows, a failure among them, ages inside the window | `logisticPeaks_mirror`, `logisticPeaks_seen_from_flat`, `logisticPeaks_seen_to_flat`, `logisticPeaks_seen_from`, `logisticPeaks_seen_to` | `LogisticPeaksMirror` | Without windows: `LogisticSolved` |
| Theorem 4 (a) | On a box the log-likelihood is at most the highest corner of tangent plane plus `g`. | written out | `logisticPeaks_corner` | `LogisticPeaksCeiling` | – |
| Theorem 4 (b) | On a box it is at most the parabola with `J`. | written out | `logisticPeaks_taylor` | `LogisticPeaksTaylor` | – |
| "`S(1 - S)` falls with the size of `t`" | So it is. | any `t` | `bell_anti` | `LogisticPeaksTaylor` | – |
| "The highest value of a parabola on a rectangle" | It is on an edge, or inside where the slopes are 0 and `J` bends down every way. | any numbers | `logisticPeaks_parabola` | `LogisticPeaksParabola` | – |
| Theorem 5 | The bound for a small `b`. | written out | `logisticPeaks_small` | `LogisticPeaksEdges` | – |
| Theorem 6 | The bound for a large `b`. | written out | `logisticPeaks_large` | `LogisticPeaksEdges` | – |
| Theorem 7 | The bounds beside the boxes. | written out | `logisticPeaks_below`, `logisticPeaks_above` | `LogisticPeaksWhole` | – |
| Theorem 8 | With all bounds below the fit on parts that cover all members there is a best answer, and no member is `ε` or more above the fit. | all rows | `logisticPeaks_ceiling` | `LogisticPeaksWhole` | – |
| "Ages that cancel" | Theorem 8 with `y_1`, `y_J` and `τ` from the ages with `c_j ≠ 0` alone, as in a fit. | all rows | `logisticPeaks_ceiling_kept` | `LogisticPeaksKept` | – |
| "The ages are divided by their stretch" | The log-likelihood changes by a number that is the same for all members. | all rows | `logisticPeaks_unit` | `LogisticPeaksKept` | – |

"Written out" is `WholeForm` with `Fair`: any numbers `N, m, d, w, e, V, V_1, c` with the signs that the page gives them. `ageLik_eq` and `wholeOf_fair` say that the log-likelihood of the rows is one of these. A fit adds up ranges and windows of the same length first; that is one of these too.

**Read exactly.** A best `a` is a peak in `a` alone: near it every other `a` is lower. If the numbers `V, -c_1, …` are not all 0 a highest point near which none is higher is one (`logisticPeaks_best_of_localMax`); if they are, `ℓ` does not depend on `a`.
In Theorem 4 (b) both half sides are above 0, as `k / h` and `h / k` ask for.
In Theorem 6 `b_1` is above 0, which the page did not say; it matters only without a failure at a known age (`N = 0`). A fit starts from `b_1 ≥ 20`, so no answer rested on it.
Theorem 3 (b) gives the slope of the curve at `b_0`; at the other points of the curve it follows from the theorem there.
Theorem 5 is true without `b_0 ≤ 1`.

**What no theorem says.** The bounds are computed in double precision. The allowance for the rounding, and that the boxes of a fit cover what Theorem 8 asks for, are the program's and not proven here. That the search finds every peak is not claimed by the page.

"Read on the data" (which data have `S` at most 1, or 0, and that two peaks at one shape need an entry or the end of a window after the end of a range) is a remark and not in Lean.

**Tried against the package.** The chance of each kind of row and the log-likelihood, as defined in `LogisticPeaksRows.lean`, and for the LogLogistic as in `LogisticPeaksLog.lean`, against `model.log_likelihood_at` on 600 random samples of 3 to 11 rows of all kinds, with and without windows, half of each family, at three members each: the
largest difference was 2e-12 of the value. The number `S` was the same as the fit's own (`sign_changes`) on the 560 samples on which it was compared.

**Found wrong on the page:** the condition `b_1 > 0` in Theorem 6 was missing, and Theorem 8 did not say that ages that cancel are left out, as a fit does. Both are on the page now.
