# multistate.rst: competing risks and multi-state models

All files are in the page's order. A rate or a share can be 0 in the models of states. Lean's `log 0` is 0, so wherever a chance can be 0 the Lean theorems compare
the likelihood itself, a product of powers of chances (`0 ^ 0 = 1`), and not its log. Weights are real numbers above 0 (counts of a table can be 0).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 (a) | the mean time within a window is below `1 / κ`, and `κ V ≤ m` | a window `w > 0`, `κ > 0` | `multistate_window_mean` | MultistateWindows | |
| Lemma 1 (b) | the variance of the time within a window is at most `w² / 12` | a window `w > 0`, any `κ` | `multistate_window_variance` | MultistateWindows | |
| Lemma 2 | the shares seen are the one best, and the difference is `∑ D (r - log (1 + r))` | counts above 0; for the product form also of 0 | `multistate_shares_best`, `multistate_shares_difference`, `multistate_shares_product` | MultistateWindows, MultistateTwoWay | |
| Theorem 1 | there are best hazards exactly if some unit is known to have stayed for some time, and then they are the one point of zero slope | all four kinds of row, with weights | `causes_constant_best_iff`, `causes_one_zero_slope` | MultistateCauses | after it: the climb; that a late entry is counted from the entry; that the Rayleigh is the Exponential in the squares of the ages |
| Theorem 2 | a fit is short of the best by at most the difference of the shares and that of one concave function | as Theorem 1 | `causes_ceiling` | MultistateCauses | |
| Theorem 3 | the log-likelihood is concave in the parameters | every way out known, hazards log-linear in the parameters | `causes_covariates_concave` | MultistateCovariates | the remark that it is false with a way out not known |
| Theorem 4 | there is a best answer exactly if every safe direction changes no hazard of a row that says something | as Theorem 3, no unit that left at the time of its entry | `causes_covariates_best_iff` | MultistateCovariates | the climb; that the code's linear programme finds the direction |
| Theorem 5 | there are best rates exactly if in every state that was left some unit stayed, or left at a known time; a rate whose move was never seen is 0 in them, but for the rates out of states in which no gap starts, which are free | visits and moves at known times, every move into a final state | `visits_final_best_iff`, `visits_final_unseen_zero`, `visits_final_free` | MultistateFinal | |
| Theorem 6 | the shares seen are a ceiling, reached only where every chance is the share seen | groups of gaps, each with a length and rates of its own | `visits_shares_ceiling` | MultistateVisits | |
| Theorem 7 | without a way back there are best rates if every state that is left, and that a unit can have been in, was seen at a visit that is not its unit's first | visits | `visits_no_return_best_exists` | MultistateNoReturn | |
| after Theorem 7: a visit that says only "one of several states" | there are best rates if every state that is left, and that a unit can have been in, was seen alone at some visit that is not its unit's first | whole records of visits, each of one state or a set (or with a chance of the record in each state) | `records_sets_best_exists` | MultistateRecords, MultistateRecordsBest | |
| after Theorem 7: known times, rates that change at given times | there are best rates if every such state was seen, alone, at both ends of a gap that reaches into the period, for every period | whole records: visits, moves at known times from a known state or from any, sets of states, periods | `records_known_times_best_exists` | MultistateRecordsBest | |
| Theorem 8 | there are no best rates if a state is left for final states only, no visit but a unit's first saw it, and a unit went over some gap that ends in the last period by way of it alone | whole records, as above; also with covariates (rates above 0, of which those out of the state in the period can all be made `c` times as fast) | `records_none_first_visits`, `records_none_first_visits_covariates`; what faster rates do to one gap: `chance_faster`, `exists_faster` | MultistateThrough, MultistateFirstVisits | |
| after Theorem 8: healthy, ill and dead without recovery | the first two cases are Theorems 7 and 8 | | | | the third (nobody ever found ill: the best share of the way by the illness is 0) is not in Lean |
| Theorem 9 (a) | with the total rate held the likelihood is log-concave in the share, so that two tops with one total are joined | gaps of any lengths | `two_way_share_concave`, `two_way_tops_joined` | MultistateTwoWay | |
| Theorem 9 (b) | there are best rates exactly if the two shares that moved add to less than 1, and they are then the only top | gaps of one length, some from each state | `two_way_one_length` | MultistateTwoWayOne | |
| Theorem 10 (a) | there are best rates exactly if some rates have `ℓ ≥ B` | gaps of any lengths | `two_way_best_iff` | MultistateTwoWay | |
| Theorem 10 (b) | there are if `c > 0` for the shortest gap; for one length that is the condition of Theorem 9 | gaps of any lengths | `two_way_best_of_shortest`, `two_way_odds_one_length` | MultistateTwoWay | |
| Theorem 10 (c) | there are none if every gap ends in the same state and some unit moved | gaps of any lengths | `two_way_none_same_end` | MultistateTwoWay | |
| Theorem 11, first | for every `J` there are gaps of `J + 1` lengths with best rates and `J + 1` peaks | `10000 ^ j` as lengths | `two_way_many_peaks` | MultistateTwoWayPeaks | |
| Theorem 11, second | there are gaps of two lengths with two best answers | as on the page | `two_way_two_best` | MultistateTwoWayTwoBest | |
| Theorem 12 | the three ceilings over a range of the total rate | gaps of any lengths | `two_way_ceiling_range`, `two_way_ceiling_above`, `two_way_ceiling_below` | MultistateTwoWayCeiling | rounding, and the search for the highest point in the share |
| Theorem 13 | there are no best rates under the page's three conditions | gaps of any lengths | `two_way_none` | MultistateTwoWayCeiling | rounding |
| Theorem 14 | there is a best answer, and where the times are spread more than the page's bound no best answer has two equal rates, so that there are two | deaths at known times | `illness_best_exists`, `illness_two_best` | MultistateIllnessTwo | |
| Theorem 15 | the ceiling over a box around a middle at which no chance is 0 | all seven kinds of row, with weights | `illness_box_near`, `illness_box_sizes` | MultistateIllnessBox | rounding |
| Theorem 16 | the ceilings of each chance over any box, with ends of 0 and infinity | as Theorem 15 | `illness_box_one`, `illness_box_second`, `illness_box_last`, `illness_box_rate`, `illness_box_density`, `illness_box_density_split`, `illness_box_density_far` | MultistateIllness | rounding |
| Theorem 17 (a) | the log-likelihood is a sum over the shares and a function of the total rates | every move seen, at a known time or in an interval, with weights | `intervals_split` | MultistateIntervals | |
| Theorem 17 (b) | there are best rates if every `D_r > 0` and `T_r > 0` | as (a) | `intervals_best_exists` | MultistateIntervalsBest | |
| Theorem 17 (c) | one top if every interval ends in a final state (and `D_r > 0`, `T_r > 0`); if not, two units have two best answers | as (a); the units of the page, `ε = 0.01` and the times 1 and 7 | `intervals_one_peak`, `intervals_two_best` | MultistateIntervalsPeaks | |
| Theorem 17 (d) | the ceilings over a box around a middle, and over any box | as (a) | `intervals_box_near`, `intervals_box_any` | MultistateIntervalsBest, MultistateIntervals | rounding |
| Theorem 18 | the likelihood is log-concave, there are best rates, and a flat place is the best one | moves at known times, units seen only because they reached a state in time by one way alone; time spent in every state that is left | `reached_concave`, `reached_best_exists`, `reached_only_best` | MultistateReached | |
| Theorem 19 | there is a best answer if the rows alone of every cause are enough | causes with a location and a slope, on the age or its log, some with a given slope (Exponential, Rayleigh, any Weibull shape); failures at known ages, windows with an end, causes not known, weights; late entries if all slopes are given | `causes_best_of_alone`; the bound by the causes alone: `lik_le_alone`; continuity: `lik_lawsAt_continuous` | MultistateLawsContinuous, MultistateLawsEnough, MultistateLawsEnoughRates | windows without an end (the package refuses them, and the page's proof asks for an end too) |
| Theorem 20, part 1 | no best answer: the failures from `k` at known ages are at one age, which every row alone allows; the likelihood has no upper limit | any families of laws with a density above 0 on their supports, `k` of a location and a slope; failures at known ages, windows with ends anywhere, causes not known, late entries, weights | `causes_none_one_age`; any family that gathers with a density without limit: `gathering_none_one_age` | MultistateLaws, MultistateLawsNone, MultistateLawsFamilies, MultistateLawsOther | the Beta, the Beta4 and the Uniform (see below) |
| Theorem 20, part 2 | no best answer: all windows of `k` open at one age, just after which its law can gather | as part 1, two or more causes | `causes_none_after_look`, `gathering_none_after_look` | MultistateLawsGather, MultistateLawsFamilies, MultistateLawsOther | as part 1 |
| Theorem 20, part 3 | no best answer: the failures from `k` were found at a first look, with a mean `y` not above that of the others | as part 1, no late entry | `causes_none_flat` | MultistateLawsFlat | |
| Theorem 20, last sentence | no best answer: an Exponential or a Rayleigh (or a Weibull of any given shape) whose rate can grow without end | windows that open at each unit's entry, two or more causes; one failure at least known to be from `k`, or in a window that ends | `causes_none_at_once` (`laws_none_at_once`) | MultistateLawsFlat | |
| Theorems 21 to 23 | | | | | not done yet |
| Theorem 24 | with the names of two hidden states exchanged the likelihood is the same, so that every top has a twin | looks at any times, with moves at known times, any records | `hidden_states_renamed`, `hidden_states_every_peak_twice`, for a strict peak `hidden_states_every_strict_peak_twice` | MultistateVisits | |
| Theorem 25, part 1 | no best answer: laws that are stretched about an age inside every window | all laws of a location and a slope on one axis | `causes_none_stretched` | MultistateLawsStretch | |
| Theorem 25, part 2 | with one look at one age: no best answer if no unit is still running; if some are, the best answers are the laws with the shares seen, and there are some with any shapes | laws that can be moved by a factor or by a shift | `looked_once_none`, `looked_once_best`, `looked_once_many`; that any chances can be reached: `moves_reach` | MultistateLawsMove, MultistateLawsShares | laws whose support starts at an age that the move changes (an offset), and laws with a density of 0 in the middle of their support |
| Theorem 25, part 3 | no best answer: one window for all, and a law that gives a chance to the ages before it | the others as in part 2, or of a location and a slope | `one_window_none` | MultistateLawsEarly | as part 2 |
| Theorem 26 | no best answer: all failures of `k` are in the last window | two causes, families as in Theorem 20 | `causes_none_last_window`, `gathering_none_last_window` | MultistateLawsGather, MultistateLawsFamilies, MultistateLawsOther | |

*How far "best" goes.* In Theorems 5 to 17 the rates can be 0 and the best is over all rates that are allowed. In Theorems 1 to 4 and 14 they are above 0, as on the page.

*Proofs that are not the page's.* Lemma 1 (b) by three derivatives in place of the partial fractions of `1 / sinh²`. Theorem 7 by a bound that the page does not have: without a way
back, the total rate of leaving a state times the chance to be in it a time `t` later is at most `C / t`, with one `C` for all rates (`leave_mul_chance_le`). Theorem 10 (a) in
`y = e^{-s}`, in which the limit without end is the point `y = 0` of a closed square. The known times after Theorem 7: every total rate is at most the largest, `x`, and the
likelihood at most `A (1 + x) ^ N e ^ (- a x)`. Theorem 8 with the total rate doubled, in place of made large. Theorem 25, part 2 (`moves_reach`): in place of moving
one law after the other, the places are taken with no chance above what is asked for and the highest sum of the places.

*The laws of Theorems 20, 25 and 26* are densities over the ages, above 0 after the start of the support, so that a cause on the log of the age can stand beside one
on the age (a Weibull beside a Normal). "Inside the support" then has to be read as: of every cause. A best answer is one with a likelihood above 0.

*Other families that gather* (MultistateLawsOther). Theorems 20 (parts 1 and 2) and 26 ask of the family of `k` only `Peaks`: laws that gather at each age of the support, with
a density there without a limit. It is proved of the families of a location and a slope (`scale_peaks`), and so of all that hold one, and of the Gamma (`gamma_peaks`, by the density at
the median and Stirling's formula), the Generalized Gamma (`genGamma_peaks`), the Generalized F (`genF_peaks`), the exponentiated Weibull (`expoWeibull_peaks`) and the
Birnbaum-Saunders (`bs_peaks`). Their densities are those of the package (tried at four ages: 1e-15; the Generalized Gamma of SurPyval has more laws than are here, those with `Q ≤ 0`,
of which it is not proved that they are laws: that does not touch the proof). Not in Lean: the Beta, the Beta4 and the Uniform, whose support ends, or whose ends are
parameters, for which the package refuses on parts 1 and 2 as well.

*Tried against the package.* The chances as the Lean files define them, written out in Python, against the log-likelihood of a fit on random samples: `PanelMultiState` for final states,
two states, healthy-ill-dead and four states with a way round (with moves at known times too), the closed forms of the causes, the two states and healthy-ill-dead against the same fits,
the ceilings of Theorem 12 against `_two_way_proof`, `ParametricMultiState` with moves in intervals (Exponential), and `PanelMultiState` with misclassification summed over all true
histories; competing risks with windows, known ages and late entries (Weibull, LogNormal, Normal, Exponential, LogLogistic, side by side); whole
records with periods, sets of states and both kinds of known time; and `ParametricMultiState` with units seen only because they reached a state. The package refused
one sample made for each part of Theorems 20, 25 and 26. The largest difference was 7e-14 of the value (5e-12 for the ceilings, whose highest point the check took from a grid).

*Found on the page.* Nothing false so far. One thing that it does not say: in Theorem 5 the rates out of a state in which no gap starts enter no chance, so that they are 0 in *some* best
rates and not in all. (It is on the page now.) Theorem 17 (c), one peak, needs the conditions of (b). (On the page now.) Theorem 20, part 3, takes a mean
over the units that did not fail from `k`: there has to be one. Part 1: "inside the support" is of every cause. Theorem 25, part 1, does not need failures from every cause.
