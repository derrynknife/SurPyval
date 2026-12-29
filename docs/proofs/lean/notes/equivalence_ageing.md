# equivalence_ageing.rst

Read: READY at 99ee9bede

Files that begin with `Equivalence`. A reading is a pair, one number for each clock; `age t` is `(1 - t) h + t s`, the page's age at the share `t` of the second clock (`t = 1`: that clock alone), and `clock k` is
`h + k s`. The life is any `Law` (`DirectSpacingsLaw.lean`): a smooth log density with a second slope below 0, of the log age, with a place `a` and a shape `b`. The Weibull (`smallest`), the LogNormal (`normal`) and the LogLogistic
(`logistic`) are such laws; the Exponential is the first with the shape held at 1; the log of a Gamma is one for each shape (`logGamma`, with `b` held at 1). The likelihood is a product, which is 0 where the log-likelihood is minus infinity.

"Any censoring" is failures at known ages, units still running, units found failed and intervals, by weights above 0.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | A failure's density by a clock, and that a pace of covariates only moves the log age. | One failure | `two_clocks_density` | `EquivalenceModel` | |
| Theorem 1 | Weibull, LogNormal, LogLogistic: a best answer exactly if no share gives one combined age, not all of these rows read 0 on one clock, and some `k` does as well as the second clock alone. | An exact failure, any censoring, no late entry | `two_clocks_best_iff` | `EquivalenceBest`, with `EquivalenceExists`, `EquivalenceNone` | |
| Corollary | The third holds of itself where a failure has not been on the second clock. | The same | `two_clocks_third_of_itself` | `EquivalenceBest` | |
| "Deciding 1" | Two failures that differ have one age at one `k` at most. | Two failures | `two_failures_one_age` | `EquivalenceBest` | Failures all alike: that each other row then leaves one linear inequality in `k`; and the arithmetic |
| Theorem 2 | Exponential: the same without the first condition. | As Theorem 1 | `two_clocks_best_iff_exponential` | `EquivalenceBest` | |
| Theorem 3 | Gamma: a best answer exactly if the first holds and `D(k) ≤ D(∞)` for some `k`. | Failures alone | `two_clocks_best_iff_gamma` | `EquivalenceGamma`, with `EquivalenceGammaShape` | |
| Proposition 1, first; Proposition 2 | No upper limit if one age suits every row at some share, an end included. | An exact failure, any censoring, late entry or not | `late_entry_no_limit`; for a Gamma `late_entry_no_limit_gamma` | `EquivalenceEntry`, `EquivalenceGammaNone` | |
| Proposition 1, second; Proposition 2 | No best answer if one age is inside every range. | No exact failure, some unit known to have failed, late entry or not | `no_failure_no_best`; for a Gamma `no_failure_no_best_gamma` | the same two | |
| Theorem 4 | Exponential: concave in the two rates; strictly, with one best and no lower peak, if two readings are not in one proportion. | Any censoring, late entry | `two_clocks_exponential` | `EquivalenceExponential` | |
| Theorem 4a | All in one proportion: best at `k = 0`, none, or every `k` alike. | The same | `two_clocks_one_proportion` | `EquivalenceExponential` | |
| Theorem 4b | For each of three families two best answers, at `k` and `1 / k`, `k` not 1. | The data named | `two_clocks_two_best` | `EquivalenceTwoBest` | (The page's decimals: other bounds are used, with room to spare) |
| Theorem 5 | Gamma: the best `k` is the Exponential's, there is one at most, and no lower peak. | Failures alone, at different rates of use | `two_clocks_same_clock_gamma`, `two_clocks_one_peak_gamma` | `EquivalenceGamma` | |
| Lemma 2 | The log of the effective age bends up, its slope is between 0 and the longest gap, and what it is far out. | Any gaps above 0 | `service_age_bends_up` | `EquivalenceGaps` | |
| Lemma 3 | The highest density is `-N log Δ` within a constant. | Failures | `service_density_highest`; for a Gamma `service_density_highest_gamma` | `EquivalenceSpread` | (Stronger than the page for a Gamma: at every `Δ`, not only up to 1) |
| Theorem 6 | Exponential life: a best answer exactly if some failure is below the greatest and some above the least time since a service; it is the only one. | Failures and units running, late entry or not | `service_exponential` | `EquivalenceService` | |
| Theorem 7 | Enough for a best answer. | An exact failure, any censoring, no late entry | `service_enough` | `EquivalenceEnough` | |
| Theorem 8 | Where the highest log-likelihood goes as `b → ∞` and `b → -∞`. | Failures alone; Weibull, LogNormal, LogLogistic, Gamma | `service_far_right_apart` (1), `service_far_right_often` (2), `service_far_right_one` (2 and 3), `service_far_left`; for which families: `highest_bySpread`, `highestGamma_bySpread` | `EquivalenceEnds` | (For a Gamma the first line is bounded from below too) |
| Theorem 9, 1 | Power rate, `p` held: a best answer exactly if no `θ` gives one age and some does as well as the limit at 0. | An exact failure, any censoring, no late entry | `power_rate_best_iff` | `EquivalenceBest` | |
| Theorem 9, 2 | Both free: no upper limit if a failure is at the longest time since a service. | The same | `power_rate_no_limit` | `EquivalencePower` | |
| Theorem 10 | A climb goes to the best answer. | Those of Theorems 4 and 6 | `two_clocks_climb_arrives`, `service_climb_arrives`; for any strictly concave function `climb_concave` | `EquivalenceClimb` | |
| Theorem 11 | One ceiling at every `q`. | Any censoring, covariates | `equivalence_one_ceiling`; the pair of lines `equivalence_pair_of_lines`; a Gamma, failures alone `equivalence_one_ceiling_gamma` | `EquivalenceCeiling`, `EquivalenceGammaShape` | |
| Theorem 12 | The ceiling over a range is at most the larger of two numbers. | The same | `equivalence_range`, `equivalence_range_exponential`, `equivalence_range_pair`; for a Gamma `equivalence_range_of_convex` with `gamma_ceiling_bends_up` | `EquivalenceRange`, `EquivalenceHalfLines` | |
| "The bends used" | Which way each log age bends. | | `equivalence_age_bends_down`, `equivalence_age_bends_up`, `service_age_bends_up`, `power_age_bends_up` | `EquivalenceRange`, `EquivalenceGaps` | |
| "The cover": the ends | A clock with readings of 0; `b → ∞`; `b → -∞`; `p → ∞` with `θ` held: what settles a whole half-line. | | `two_clocks_half_line`; `service_age_far`, `service_half_line_right`, `service_half_line_right_exponential`, `service_half_line_right_gamma`, `service_half_line_right_pair`; `service_age_far_left`, `service_half_line_left`; `power_half_line` | `EquivalenceHalfLines` | How the code chooses its ranges |
| Theorem 13 | A cover that is settled: nothing is more than `1e-6` above the fit, and there is a best answer. | Any censoring, covariates, an exact failure | `equivalence_cover_all`, `equivalence_cover_best` | `EquivalenceCover` | |
| | | The same without an exact failure: ranges settled by the pair of lines | `equivalence_cover_all_unseen`, `equivalence_cover_best_unseen` | `EquivalenceCover` | |
| | | An Exponential, any censoring; a Gamma, failures alone | `equivalence_cover_all_exponential`, `equivalence_cover_best_exponential`, `equivalence_cover_all_gamma`, `equivalence_cover_best_gamma` | `EquivalenceCoverOthers` | |
| "An Exponential on two clocks" | Tangent planes: a ceiling, and a best answer. | Any censoring, late entry, no covariates | `two_clocks_planes` | `EquivalencePlanes` | That the code's places and slopes are as the theorem asks (by hand: at `k = 0` it takes places on both sides in `u`, so some plane falls in `u`; every slope in `v` is at most 0, and not all are 0, as along `v = 0` that slope falls strictly with `u` where a failure or the linear part has any of clock 2; so along every way out some plane falls), and rounding: Theorems 5 and 6 of "Proofs That a Fit Has a Solution" (`fit_verified`), which also serve the Exponential life with an exponential rate, concave everywhere (`ell_strict`) |
| "There is none" | Everything is below the edge's value: no best answer. | | `equivalence_none_at_edge`, `equivalence_edge_unseen` | `EquivalenceHalfLines` | The three shapes for the edge of a Weibull with late entry |
| Theorem 14 | Late entry, Weibull: a ceiling over a rectangle. | Failures and units running; two clocks, or a power rate with `p` held | `late_entry_best_scale`, `late_entry_rectangle`; with a known term that moves `late_entry_rectangle_known`, `late_entry_known_line` | `EquivalenceLateEntry` | |
| After Theorem 14 | Large and small shapes, at each `t` (so `C` may be any number); and that pieces which cover the model prove it of all. | The same | `late_entry_large_shapes`, `late_entry_small_shapes`; `late_entry_cover` | `EquivalenceHalfLines`, `EquivalenceLateEntry` | Ages that go to 0 at an end; which strips the code takes |

## How it is put

- In Theorems 1 and 2 `BothUsed` is what the page takes for granted: neither clock reads 0 on every row, as such data are refused before. Theorem 3 asks the same of the failures.
- `D` of Theorem 3 (`apart`) is a number or infinity: infinity where some age is 0 and others are not.
- `ell` of Theorem 4 takes a unit found failed after a late entry as failed between the two readings (`failedBetween`), not as `failedBy` with an entry. In `Watched.lik` (Propositions 1 and 2) it is `failedBy` with an entry.
- In Theorem 7 an interval's upper history goes on from its lower one: the same gaps, the last one longer, or closed by a service and followed by others (`GoesOn`).
- In Theorem 8 the highest at `b` is a supremum among the numbers with `±∞`, so that "goes to infinity" is said of it whatever happens at a single `b`. The longest and the shortest gap that are not in every list equally often are there if the lists are not all the same (`differs_ends`).
- Theorem 13: `Touch.Level` is what Theorem 11 asks of a place, and `Touch.Firm` adds that the second slope along every line of `(a, γ)` is below 0 there: the page's positive definite second derivative. The numbers `q` outside `I` are those that a settled end takes away.
- In Theorem 10 the climb is that of "Proofs That a Fit Has a Solution", Theorem 4 (`climb_converges`).

## Tried against the package

The likelihoods of the Lean files, written out again, are those of the package (`_log_lik` of `equivalence.py`, `log_lik` of `_service_data.py`) to `1e-14` of themselves, on 300 random samples of each with all four kinds of row, readings of 0, late entry on both clocks, five
families, and the exponential and the power rate: but for the known term `Σ n log h` (`log s` for a failure at 0 on the first clock), that the page leaves out too. In 16 of the 4,500 comparisons a chance was 0 in double precision, and they say nothing.

The best `k` of `GammaEquivalence` and of `ExponentialEquivalence` were the same on 36 random samples of failures, to the `7e-5` to which the searches go; four had no best in either. On the data of Theorem 4b the three fits are at `k` of 246, 0.0014 and 0.0010, and "verified". The
failures with the gaps (3, 10) and (10, 1) are refused.

## Not theorems

Rounding, and the allowances of the code; "One effective age" in double precision; the lines "False" and "Not proven" of the page's table (two peaks by computation); the search.

## Found wrong on the page

Mended on the page (commits of their own on this branch):

- Proposition 1, its second sentence, did not ask that some unit is known to have failed. Without one, units that came late and whose first clock has stood still since have the likelihood 1 at `k = 0`, a best answer. The package refuses data without a failure before it comes to this. And the sentence is
  not for an Exponential either, whose shape is held (found by the reader: a unit found failed at (2, 1) and two running at (1, 1) and (1, 2) have a best Exponential). The package fits that one.
- Theorem 1, the proof that the first condition is needed, was wrong at `t = 0` for an interval that has the same first reading at both ends. The statement is right.
- Not wrong, but missing, though the code rests on it (found by the readers): the end `p → ∞` with `θ` held, the known term of a power rate in Theorem 14, and the tangent planes of an Exponential on two clocks. They are on the page now, and in Lean.
