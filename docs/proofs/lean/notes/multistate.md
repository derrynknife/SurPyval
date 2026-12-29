# multistate.rst: competing risks and multi-state models

All files are in the page's order. A rate or a share can be 0 in the models of states. Lean's `log 0` is 0, so wherever a chance can be 0 the Lean theorems compare
the likelihood itself, a product of powers of chances (`0 ^ 0 = 1`), and not its log. Weights are real numbers above 0 (counts of a table can be 0).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 (a) | the mean time within a window is below `1 / κ`, and `κ V ≤ m` | a window `w > 0`, `κ > 0` | `multistate_window_mean` | MultistateWindows | |
| Lemma 1 (b) | the variance of the time within a window is at most `w² / 12` | a window `w > 0`, any `κ` | `multistate_window_variance` | MultistateWindows | |
| Lemma 2 | the shares seen are the one best, and the difference is `∑ D (r - log (1 + r))` | counts above 0; for the product form also of 0 | `multistate_shares_best`, `multistate_shares_difference`, `multistate_shares_product` | MultistateWindows, MultistateTwoWay | |
| Theorem 1 | there are best hazards exactly if some unit is known to have stayed for some time, and then they are the one point of zero slope | all four kinds of row, with weights | `causes_constant_best_iff`, `causes_one_zero_slope` | MultistateCauses | the paragraph on the climb after it |
| Theorem 2 | a fit is short of the best by at most the difference of the shares and that of one concave function | as Theorem 1 | `causes_ceiling` | MultistateCauses | |
| Theorem 3 | the log-likelihood is concave in the parameters | every way out known, hazards log-linear in the parameters | `causes_covariates_concave` | MultistateCovariates | the remark that it is false with a way out not known |
| Theorem 4 | there is a best answer exactly if every safe direction changes no hazard of a row that says something | as Theorem 3, no unit that left at the time of its entry | `causes_covariates_best_iff` | MultistateCovariates | the climb; that the code's linear programme finds the direction |
| Theorem 5 | there are best rates exactly if in every state that was left some unit stayed, or left at a known time; a rate whose move was never seen is 0 in them | visits and moves at known times, every move into a final state | `visits_final_best_iff`, `visits_final_unseen_zero` | MultistateFinal | |
| Theorem 6 | the shares seen are a ceiling, reached only where every chance is the share seen | groups of gaps, each with a length and rates of its own | `visits_shares_ceiling` | MultistateVisits | |
| Theorem 7 | without a way back there are best rates if every state that is left, and that a unit can have been in, was seen at a visit that is not its unit's first | visits | `visits_no_return_best_exists` | MultistateNoReturn | the two paragraphs after it: a visit that says only "one of several states", and known times or rates that change |
| Theorem 8 | | | | | not done yet |
| Theorem 9 (a) | with the total rate held the likelihood is log-concave in the share, so that two tops with one total are joined | gaps of any lengths | `two_way_share_concave`, `two_way_tops_joined` | MultistateTwoWay | |
| Theorem 9 (b) | there are best rates exactly if the two shares that moved add to less than 1, and they are then the only top | gaps of one length, some from each state | `two_way_one_length` | MultistateTwoWayOne | |
| Theorem 10 (a) | there are best rates exactly if some rates have `ℓ ≥ B` | gaps of any lengths | `two_way_best_iff` | MultistateTwoWay | |
| Theorem 10 (b) | there are if `c > 0` for the shortest gap; for one length that is the condition of Theorem 9 | gaps of any lengths | `two_way_best_of_shortest`, `two_way_odds_one_length` | MultistateTwoWay | |
| Theorem 10 (c) | there are none if every gap ends in the same state and some unit moved | gaps of any lengths | `two_way_none_same_end` | MultistateTwoWay | |
| Theorem 11 | | | | | not done yet |
| Theorem 12 | the three ceilings over a range of the total rate | gaps of any lengths | `two_way_ceiling_range`, `two_way_ceiling_above`, `two_way_ceiling_below` | MultistateTwoWayCeiling | rounding, and the search for the highest point in the share |
| Theorem 13 | there are no best rates under the page's three conditions | gaps of any lengths | `two_way_none` | MultistateTwoWayCeiling | rounding |
| Theorem 14 | there is a best answer, and where the times are spread more than the page's bound no best answer has two equal rates, so that there are two | deaths at known times | `illness_best_exists`, `illness_two_best` | MultistateIllnessTwo | |
| Theorem 15 | the ceiling over a box around a middle at which no chance is 0 | all seven kinds of row, with weights | `illness_box_near`, `illness_box_sizes` | MultistateIllnessBox | rounding |
| Theorem 16 | the ceilings of each chance over any box, with ends of 0 and infinity | as Theorem 15 | `illness_box_one`, `illness_box_second`, `illness_box_last`, `illness_box_rate`, `illness_box_density`, `illness_box_density_split`, `illness_box_density_far` | MultistateIllness | rounding |
| Theorem 17 (a) | the log-likelihood is a sum over the shares and a function of the total rates | every move seen, at a known time or in an interval, with weights | `intervals_split` | MultistateIntervals | |
| Theorem 17 (b) | there are best rates if every `D_r > 0` and `T_r > 0` | as (a) | `intervals_best_exists` | MultistateIntervalsBest | |
| Theorem 17 (c) | one top if every interval ends in a final state (and `D_r > 0`, `T_r > 0`); if not, two units have two best answers | as (a); the units of the page, `ε = 0.01` and the times 1 and 7 | `intervals_one_peak`, `intervals_two_best` | MultistateIntervalsPeaks | |
| Theorem 17 (d) | the ceilings over a box around a middle, and over any box | as (a) | `intervals_box_near`, `intervals_box_any` | MultistateIntervalsBest, MultistateIntervals | rounding |
| Theorems 18 to 23 | | | | | not done yet |
| Theorem 24 | with the names of two hidden states exchanged the likelihood is the same, so that every top has a twin | looks at any times, with moves at known times, any records | `hidden_states_renamed`, `hidden_states_every_peak_twice` | MultistateVisits | |
| Theorems 25 and 26 | | | | | not done yet |

*How far "best" goes.* In Theorems 5 to 17 the rates can be 0 and the best is over all rates that are allowed. In Theorems 1 to 4 and 14 they are above 0, as on the page.

*Proofs that are not the page's.* Lemma 1 (b) by three derivatives in place of the partial fractions of `1 / sinh²`. Theorem 7 by a bound that the page does not have: without a way
back, the total rate of leaving a state times the chance to be in it a time `t` later is at most `C / t`, with one `C` for all rates (`leave_mul_chance_le`). Theorem 10 (a) in
`y = e^{-s}`, in which the limit without end is the point `y = 0` of a closed square.

*Tried against the package.* The chances as the Lean files define them, written out in Python, against the log-likelihood of a fit on random samples: `PanelMultiState` for final states,
two states, healthy-ill-dead and four states with a way round (with moves at known times too), the closed forms of the causes, the two states and healthy-ill-dead against the same fits,
the ceilings of Theorem 12 against `_two_way_proof`, `ParametricMultiState` with moves in intervals (Exponential), and `PanelMultiState` with misclassification summed over all true
histories. The largest difference was 7e-14 of the value (5e-12 for the ceilings, whose highest point the check took from a grid).

*Found on the page.* Nothing false so far. One thing that it does not say: in Theorem 5 the rates out of a state in which no gap starts enter no chance, so that they are 0 in *some* best
rates and not in all.
