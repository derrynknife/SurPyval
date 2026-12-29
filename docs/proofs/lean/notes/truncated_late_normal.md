# truncated.rst, Theorem 8a

Read: READY at be333fae4

Only Theorem 8a of the page, and the check of a fit that goes with it (`surpyval/univariate/parametric/fitters/one_peak.py`, the section "A zero beside the fit").

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Theorem 8a, step 1 | `0 < N < 1`, `N² < e < N < 2 e` at every `v`, and `K̇` rises. | - | `curve_sizes`, `Kdot_mono` | `TruncatedLateNormalCurve` | |
| Theorem 8a, step 2 | `0 < D < τ² / M` at every other `v`. | - | `curve_between` | `TruncatedLateNormalCurve` | |
| Theorem 8a, step 3 | Where both slopes are 0 the second slope is below 0 in every direction, and such a place is higher than any other. | failures, one at least, and units still running, weights, ties, each watched from an age of its own or all along | `late_normal_bend_neg`, `late_normal_ridge_best` | `TruncatedLateNormalRidge` | |
| Theorem 8a | The log-likelihood of a Normal or a LogNormal has one place with the slope 0 at most, and it is higher there than at any other. | the same | `late_normal_flat_is_best`, `late_normal_one_flat`, `late_lognormal_flat_is_best`, `late_lognormal_one_flat` | `TruncatedLateNormalPeak` | |
| `one_peak.py`: `_BEND` | The third derivative of the log of the normal's survival function is never more than 0.3 in size. | - | `hazard_bend_small` | `TruncatedLateNormalBend` | |
| `one_peak.py`: a zero beside the fit | Where the two conditions on the circle hold there is a best answer, and the log-likelihood of the fit is at most `short² / (2 (1 - K r))` below it. | the same | `late_normal_beside`, `late_lognormal_beside` | `TruncatedLateNormalBeside` | the allowances for rounding (`lost`, `blurred`) |

**The definitions.** The rows are those of `NormalRegression.lean`: `LineRow` for a Normal, `Row` with `Row.onLog` for a LogNormal. A window without a start has the start minus infinity, for a LogNormal an entry at the age 0. A failure is after the start of its window, as on the page; a unit still running can be
at the start of its own, and adds nothing then. `β = 1 / σ`, `c = -μ / σ`; `Beside` has `short`, `of_b` and `bend` of the code. They do not change if the ages are counted from another age or in another unit, as the code counts them.

**Another proof than the page's.** Step 1 needs only that `N` and `e` go to 1 far out: an inequality that is broken once stays broken from there, and cannot in the limit. The page has the first terms of series up to `v⁻⁶`, worked out by a program for symbols; that program is no longer needed. In step 2 "above" is a slope and not
an integral. In step 3 the integrals over the time watched are the differences of `Rest` at its ends, and that there is one place at most is from the lowest place of the ridge between two of them. In the check the highest place of the circle is in the place of Brouwer's theorem. That 0.3 is enough was a computed
number in the code (0.2957 at -1.002); here it is a theorem, from the hazard at -0.98 and at -0.62.

**Tried against the package.** On 400 random samples of 3 to 11 units, half of them LogNormal, with counts, late entry for some and units still running, the log-likelihood of these definitions was that of the package (to 3e-15). At places beside the best answer the conditions held for both or for neither (312 and 88), and `gapOf` was
the number of `_short_by` (to 1.2e-7, its allowance for rounding).

**Not theorems.** That the steps of `direct_normal.best_late` end at the best answer: no proof of it is written anywhere. Where the second slopes are not positive the steps take a matrix above them, and near a place where they are only just positive nothing shows that the steps do not get ever shorter. The model says "verified" by the check where
they end, which is the last line of the table; where it does not hold the fit is searched for as any other. Late entries more than 100 spreads below the mean are left out of the check by the code, as they add less than any number a computer holds. When there is a best answer: Theorem 7 and Corollary 2 (`LateNormal`).

**Found wrong on the page.** Nothing.
