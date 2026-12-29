# aalen_weights.rst in Lean

Read: READY at 73705b1b0

Namespaces `Surpyval.AalenWeightsAlgebra`, `.AalenWeightsCounting`, `.AalenWeightsModel`, `.AalenWeightsCurves`, `.AalenWeightsTerms`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Theorem 1, the two parts | V is the squares at each time and the products of two times | any, ties and penalty too | `aalen_two_parts` | AalenWeightsAlgebra | |
| Theorem 1, the mean of part (2) | It is 0 where the model holds for every unit and there is no penalty | units at risk as they come; covariates and weights known just before each time | `aalen_cross_mean` | AalenWeightsCross | |
| Theorem 2 (a) | The residuals when one unit fails alone | any, penalty too | `aalen_alone` | AalenWeightsAlgebra | |
| Theorem 2 (b) | The leverage is above 0 and at most 1, and 1 exactly if no other unit tells of the covariates; then the time adds nothing | any without a penalty | `aalen_last_of_its_kind` | AalenWeightsAlgebra | |
| Theorem 2 (c) | Units that fail together and are told from all survivors leave no residual | any without a penalty | `aalen_all_of_a_kind` | AalenWeightsAlgebra | |
| Theorem 2 (d) | What a group of units alike keeps: 1 - 1/m, or 2 / (1 + ω)² of two | any without a penalty | `aalen_equal_group`, `aalen_two_alike`; for any weights `aalen_group` | AalenWeightsAlgebra | |
| Theorem 3 | The mean square of B - B* is the mean of the counts | as above, with bounded g; any penalty | `aalen_mean` | AalenWeightsModel | |
| Theorem 3, the parts | The same for the failures set aside and for the others; the two add up | as above | `aalen_mean_parts` | AalenWeightsModel | |
| Theorem 3, the parenthesis | dB* = b ds where the model holds, without a penalty, as long as the fit goes on | as above | `aalen_target` | AalenWeightsModel | |
| Theorem 4 (a) | No direction has a negative variance | any; with ties for the package's own rule | `aalen_variance_nonneg`, `aalen_package_nonneg` | AalenWeightsAlgebra, AalenWeightsTies | |
| Theorem 4 (b) | It is V up to the first failure set aside | the same | `aalen_variance_eq_robust`, `aalen_package_eq_robust` | the same | |
| Theorem 4 (c) | It does not change with the scale of the weights and the penalty | the same | `aalen_variance_scaled`, `aalen_package_scaled` | the same | |
| Theorem 4 (d) | A failure set aside adds g g', that of a fit without weights if all are 1 | one failure at the time | `aalen_variance_grows` | AalenWeightsAlgebra | |
| Theorem 5 (a) | The mean square error of the weighted Kaplan-Meier curve | hazards bounded; any entries, causes and weights known just before each time | `kaplan_meier_mean_square` | AalenWeightsKaplanMeier | |
| Theorem 5 (b) | The three terms, and Greenwood's against the fall of log S | 0 < h < 1 | `greenwood_between` | AalenWeightsTerms | |
| Theorem 5 (c) | What the squares of the influences keep of Greenwood's term | one failure, somebody left | `greenwood_share` | AalenWeightsTerms | |
| Theorem 6 | The mean square error of the weighted incidences | one hazard of each cause for all; somebody at risk up to t | `incidence_mean_square` | AalenWeightsIncidence | |
| Nelson-Aalen (text) | A failure keeps (1 - h)² (1 + κ), κ at most 1 | one failure, somebody left | `nelson_aalen_share` | AalenWeightsTerms | |

**What "intensity" means.** `Failures` (AalenWeightsCounting) has the definition of the textbooks: `rate a` is the intensity of the failure `a` given the past if for every
number `C ≥ 0` that is known just before each time the mean of `C` at the failure is the mean of `∫ C rate ds`. "Known just before" is measurable for the sets "from `u`
on, in an event known at `u`" (the predictable sets). Each failure happens once at most, and no two at one time. All else (that the errors are uncorrelated, the mean
squares) is proven from this, in `products`, `mean_square` and `mean_excess`; nothing about martingales is taken from elsewhere. That processes with given intensities
exist is not shown.

**Units that fail at one time.** `variance` sets aside the failures of a leverage above a half, as the page's definition does. The package sets aside more where several units fail
together: also those that are not above a half themselves, whose fitted hazard is, and of whose covariates no survivor tells. `packageVariance` (AalenWeightsTies) is that; with
one failure at each time the two are the same (`aalen_package_variance`). Theorem 4 (a) to (c) are proven for any rule of who is set aside (`varianceOf`) and so for the package's;
(d) is about one failure. Theorem 3 is about failures of which no two are at one time.

**How the statements are put.**
- Theorems about matrices are for each entry, with the two entries `a`, `b` any.
- "Wherever the expectations exist" in Theorem 1 is: the products of what a unit adds at two failures have means.
- `g` is bounded on the times after 0 up to `t`, for every outcome.
- In Theorem 5 (b) the statement on the geometric mean is its square root form, `√(h² · h²/(1-h)²) = h²/(1-h)`.

**Tried against the package.** The definitions of `variance`, and of the squares of the influences with the counts for Kaplan-Meier and Nelson-Aalen, worked out in Python as
they stand here, beside `AalenAdditive.fit(..., w=w)` and the variance of the weighted curves: 300 random samples of 6 to 29 units with 0 to 2 covariates, late entry, withdrawals,
log-normal weights, a third of them with a ridge penalty; 3,562 event times, of which 747 had a failure set aside. The same to 5e-11, 3e-13 and 4e-13 of their size, and the fit stops at the
same event time. `packageVariance` the same way on 400 samples with ties, 2,265 event times, 168 units set aside by the rule for ties: the same to 3e-12.

**Not a theorem of the page, and not in Lean:** the text on Fleming-Harrington's terms, on ties, on the restricted mean and the log-rank test, the limit 1/2, and the simulations.

**Found on the page, and put right there.**
- The definition of the variance did not say that the package sets aside more where several units fail together. A sentence beside it does now.
- Theorem 3 said that `g = 0` from the first *event time* on at which `A` has no inverse. `A` can have no inverse at times before that at which nobody fails (the last unit of a group is
  withdrawn, and the next failure comes later). There `g` was not defined, and `dB* = b ds` does not hold. It now says that `g = 0` also wherever `A` has no inverse, and that
  `dB* = b ds` at the times up to there at which it has one, which is what the Lean theorems are about. Nothing in the package rests on it.
- Theorem 5 (a) asked for somebody at risk up to `t`. It needs no such condition: where nobody is at risk both curves stay as they are.
