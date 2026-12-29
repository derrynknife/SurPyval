# additive_weibull.rst in Lean

Read: READY at 4fc9ee915

Namespaces `Surpyval.AdditiveWeibullData`, `.AdditiveWeibullFar`, `.AdditiveWeibullShapes`, `.AdditiveWeibullHighest`, `.AdditiveWeibullCeiling`, `.AdditiveWeibullNearZero`,
`.AdditiveWeibullExamples`. Each file is named as its namespace. The data are failures and units still running, each with a weight above 0, watched from `e ≥ 0` to `x > e`, with at least one failure.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | At one shape the support is convex and the log-likelihood concave | any, late entry too | `fixed_shape_concave` | `AdditiveWeibullCeiling.lean` | |
| Theorem 1 | Multipliers that balance give a ceiling at a shape | no late entry | `weibull_multipliers`, `gompertz_multipliers` | `AdditiveWeibullCeiling.lean` | |
| Theorem 2 | The multipliers can be moved to balance, and are a ceiling over a range of shapes | any | `moved_multipliers`, `range_ceiling` | `AdditiveWeibullCeiling.lean` | (The rounding) |
| Theorem 3 | A Weibull's ceiling for large shapes | no late entry | `weibull_far_up_from_zero` | `AdditiveWeibullFar.lean` | |
| Theorem 4 | One set of multipliers for all shapes next to 0 | any | `weibull_next_to_zero` | `AdditiveWeibullCeiling.lean` | |
| Theorem 5 | A Weibull has a highest point | no late entry; the balances of the page | `weibull_highest_from_zero` | `AdditiveWeibullHighest.lean` | |
| Theorem 6, Theorem 10, Theorem 17 | No member is more than the reported gap above the fit | as the code covers them | `weibull_fit_in_hand`, `gompertz_fit_in_hand`, `weibull_late_fit_in_hand` | `AdditiveWeibullCeiling.lean` | That the code has these numbers exactly whenever it reports a gap |
| Theorem 7 | The log-likelihood can have two peaks | five rows | `additive_two_peaks` | `AdditiveWeibullExamples.lean` | Where the peaks are |
| Theorem 8 | A Gompertz's ceiling, rising far up | no late entry | `gompertz_far_up_from_zero` | `AdditiveWeibullFar.lean` | |
| Theorem 9 | The same, falling far down | no late entry | `gompertz_far_down_from_zero` | `AdditiveWeibullFar.lean` | |
| Theorem 10 | A Gompertz has a highest point | no late entry | `gompertz_highest_from_zero` | `AdditiveWeibullHighest.lean` | |
| Lemma 2 | What the time watched costs is not below 0 on the support | any | `additive_loss_nonneg` | `AdditiveWeibullData.lean` | |
| Theorem 11 | Theorem 1 with late entry | any | `multipliers_ceiling` | `AdditiveWeibullCeiling.lean` | |
| Theorem 12 | Theorems 3 and 8 with late entry | any | `weibull_far_up`, `gompertz_far_up`, `gompertz_far_up_last_from_zero` | `AdditiveWeibullFar.lean` | |
| Theorem 13 | A Gompertz falling far down, with late entry | any | `gompertz_far_down`, `gompertz_far_down_exists` | `AdditiveWeibullFar.lean` | |
| Theorem 14 (a) | Next to the shape 0 the log-likelihood falls without limit | some unit watched from 0 | `weibull_near_zero_low` | `AdditiveWeibullHighest.lean` | |
| Theorem 14 (b) | It has the upper limit `ℓ*`, which is reached at some `v > 0`; no member is `v / x` | every unit entered late | `weibull_near_zero_limit`, `weibull_not_reciprocal` | `AdditiveWeibullNearZero.lean` | |
| Theorem 15 (a) | A Gompertz has a highest point | any | `gompertz_highest` | `AdditiveWeibullHighest.lean` | |
| Theorem 15 (b) | A Weibull has one | some unit watched from 0 | `weibull_highest` | `AdditiveWeibullHighest.lean` | |
| Theorem 15 (c) | It has one if and only if some member is at `ℓ*` or above | every unit entered late | `weibull_highest_late` | `AdditiveWeibullNearZero.lean` | |
| The example after it | No highest point; one if a late unit was watched from 0 | four rows | `additive_no_highest` | `AdditiveWeibullExamples.lean` | |
| Theorem 16 (a) | Failures at one age and nobody seen later: no upper limit | any entries | `one_age_no_limit` | `AdditiveWeibullHighest.lean` | |
| Theorem 16 (b) | With units seen later Theorem 15 decides | as there | `one_age_highest` | `AdditiveWeibullHighest.lean` | |
| The example after it | With the entry at 0.01 there is a highest point | four rows | `additive_entry_matters` | `AdditiveWeibullExamples.lean` | |

**What the theorems on the fit in hand say.** They are about the numbers that the code has when it reports a gap. These are written down as `WeibullCover`, `GompertzCover` and `LateCover`: ranges that
cover the shapes in between, each with the numbers of Theorem 2 (`RangeProof`); the ceilings of Theorems 3, 8, 9, 12 or 13 at the ends; and that of Theorem 4 next to 0. Lean shows that no
member, and in `LateCover` no point of the limit at the shape 0, is then more than the gap above the fit. They allow for the `10⁻⁸` that the code adds at large shapes, and for the units in which it counts the
scale of a falling Gompertz. Not in Lean:
- that the code's ranges hold the exact numbers (rounding; `general_prover.rst`), and that it has such numbers whenever it reports a gap. That was read, and not proven.
- that the gap is at most 1e-6: the code reports none that is larger. Lean's gap `g` is any number.
- a fit on the edge of the support, of which Theorem 6 is about the number reported. In Lean the fit is a point at which the log-likelihood is a number, and the level `L` is at most that.

**Theorem 7.** The rows are the page's. The page shows a point above -23.39 at the shape 0.6 and one at 2.35, and all below -23.8 at 1.2. In Lean the points are at 1/2 and 2, above -23.6, and all at
the shape 1 are below -23.9, as there the numbers are fractions. It then takes the highest member up to the shape 1 and the highest from there on; nothing near either is higher. So these are tops, and it is not
shown that they are strict. That they are at 0.60 and 2.35, as high as each other to within 0.003, and the page's levels at 0.6, 1.2 and 2.35 are computed, and not in Lean.

**Tried against the package.** `logLik` and the support as they stand here, worked out in Python, beside `neg_ll` of the additive hazards models with a Weibull and a Gompertz baseline: 210 random
samples of 6 to 15 units with one or two covariates and weights of 1 to 3, a third with no late entry, a third with some, a third where all entered late, each at 60 random shapes, scales and
coefficients. 8,442 points were in the support for both, with the same value to 2e-15 of its size; 16,454 were outside for both; none was inside for one alone. 64 at which a limit was 0 to within rounding were left
out. The ceilings of the far ends beside `far_up`, `gompertz_up`, `gompertz_down` and `late_down` of the code, with the balances that it finds: 2,561 pairs, the same to 1e-12; where the condition on `S` fails
both say so. None of 4,178 random members of those shapes was above its ceiling. (Four fits were refused, and are not among them.)

**Found on the page, and put right there.** For a rising Gompertz with late entry the code leaves out the factor `1 - e^(-S Δ)` of `κ` where the unit `k` was watched from 0, though others entered late. That is
right, and gives a lower ceiling, but Theorem 12 had the factor always. A sentence after it says so now, and `gompertz_far_up_last_from_zero` is the proof. No number of the package changes.

**Not needed.** The factor `C` of Theorem 9 is not needed (Theorem 13 has none). It only makes the ceiling a little higher.
