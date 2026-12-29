# semiparametric.rst

The whole page: its ten theorems with 3a, 3b and 5a, the three lemmas, the corollary, the first of its two examples of two peaks, and the claims in the text that the code uses. Nothing was found false, and no condition is missing.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma A | If the function goes to minus infinity along every open direction, or one that is held level, there is a highest point; it is one, up to directions that move nothing. | any strictly concave, closed function of linear forms on a polyhedron | `lemmaA_exists`, `lemmaA_same`, `lemmaA_one` | `SemiparametricLemmas.lean` | |
| Lemma B | Newton's steps, shortened until they go up enough, arrive at the highest point from any start. | a concave function with two slopes, where the points as good as the start are bounded | `lemmaB_step`, `lemmaB_values`, `lemmaB_arrives` | `SemiparametricClimb.lean` | |
| The steps | Only curves with one value for each block of right and left ends need be looked at. | known ages, intervals, found failed, still running, one cause, no truncation, ages in any order | `blocks_lose_nothing`, `blocks_curve` | `SemiparametricBlocks.lean` | |
| Lemma C | A direction separates exactly if it is at least as high in each unit known to have failed by an age as in each unit known to be running then. | as above | `separates_iff` | `SemiparametricIntervals.lean` | |
| Theorem 1 | There is a highest point exactly if no direction separates strictly; all of them give every row the same chance; there is one, and the climb arrives, if no direction but 0 is level; there is no lower peak. | as above, over all curves | `curves_best_iff`; over the blocks `intervals_best_iff`, `intervals_same_chance`, `intervals_one_best`, `intervals_no_lower_peak`, `intervals_climb` | `SemiparametricBlocks.lean`, `SemiparametricIntervals.lean` | |
| Corollary | A covariate with one value in every two units that are compared has a coefficient that drops out. | as above | `intervals_drops_out` | `SemiparametricIntervals.lean` | |
| Corollary, the same with late entry, several causes and right truncation | The same where a covariate has, for each step, one value in all the units whose chance depends on the hazard in it. | everything mixed, as in Theorem 5 | `aliased_any` | `SemiparametricRemarks.lean` | |
| Theorem 2 (a) | With a failure age that no unit ran through, and an entry after it, there is no highest point. | failures at known ages, late entry | `late_none` | `SemiparametricLateEntry.lean` | |
| Theorem 2 (b) | Otherwise there is one exactly if no direction has every failure at least as high as every unit that ran through its age, one of them strictly. | the same | `late_best_iff`; one point and the climb `late_one_best`, `late_climb`; no rise anywhere else `late_only_at_failures` | `SemiparametricLateEntry.lean` | |
| Theorem 2 (c) | There is no lower peak. | the same | `late_no_lower_peak` | `SemiparametricLateEntry.lean` | |
| Theorem 3 | If every failure is of one of the kinds (i) to (iii), the log-likelihood is concave in the coefficients and the logs of the hazards gathered in the runs, and has no lower peak, not even where the first rises of a run are 0. | any number of causes, known and unknown; intervals; late entry; steps with an infinite hazard | `causes_concave`, `causes_no_lower_peak` | `SemiparametricCausesConcave.lean` | |
| Theorem 3a | Without truncation no baselines have a higher likelihood than the best that rise at the innermost intervals. | several causes; no failure of another or unknown cause may lie in the interval of a failure whose age is not known | `innermost_enough`, `innermost_lik_le` | `SemiparametricInnermost.lean` | Baselines with an infinite hazard, which are limits of the others |
| Theorem 3b | The same with late entry, for the steps that an interval of one of the cause's failures covers. | the same, with late entry | `late_steps_enough`, `late_lik_le` | `SemiparametricBaselines.lean` | As above |
| Theorem 4 | Proportional odds: a highest point exactly if no direction but 0 has every failure at least as high as every unit last seen at its age or later; it is the only one, no other point is flat, and the climb arrives. | failures at known ages and running units, no entry after the first failure | `odds_best_iff`, `odds_one_best`, `odds_flat_is_best`, `odds_climb` | `SemiparametricOddsBest.lean` | |
| Theorem 5 | Conditions 1 to 3 are enough for a highest point; with one covariate, 2 can be a strictly higher and a strictly lower unit at each step. | proportional hazards with intervals, late entry, right truncation, any number of causes | `mixed_exists`, `mixed_exists_one_covariate` | `SemiparametricMixedBest.lean` | |
| Theorem 5a | If the check of the Turnbull estimate answers "exists", condition 1 holds; with late entry and known ages it answers "does not exist" exactly on the data of Theorem 2 (a). | any windows; late entry and known ages | `check_gives_cond1`, `check_late_iff` | `SemiparametricCheck.lean` | |
| Theorem 6 | Proportional odds with late entry: a highest point if no direction but 0 has every failure at least as high as every unit watched from the start and seen at its age or later. | failures at known ages and running units, any entries | `odds_late_exists` | `SemiparametricOddsLate.lean` | |
| Two peaks, proportional odds by hand | The profile of the five units is highest at 0 alone, falls, and comes back to the same height, so it has a lowest point in between. | the page's five units | `two_peaks_best`, `two_peaks_below`, `two_peaks_back`, `two_peaks_lowest` | `SemiparametricTwoPeaks.lean` | |
| Two peaks, hazards | The profile of seven units falls between two higher places. | the page's seven units | none | | All of it: the page says that it rests on a computation, and does not call it proven |
| Theorem 7 | Tangent planes at points about the fit give a ceiling, and the points as good as a given one are bounded. | any concave function, some parameters held at 0 | `planes_ceiling`, `planes_bounded` | `SemiparametricPlanes.lean` | That the rounding stays within its allowance, which the page says is not proven |
| Theorem 7, a run's first increments at 0 | Leaving them out loses nothing. | any log-likelihood that is concave in their logs | `plane_without_first_rises` | `SemiparametricRemarks.lean` | |
| Theorem 7, steps that no unit ran through, steps that never help | An infinite hazard is the best in the first, and the hazard of the second can be moved. | one cause | `certain_step`, `certain_step_limit`, `step_never_helps` | `SemiparametricRemarks.lean` | |
| Theorem 8 | Proportional odds: one Newton step at the fit gives a ceiling. | the setting of Theorem 4 | `odds_one_look`, `one_look_ceiling` | `SemiparametricOdds.lean`, `SemiparametricOneLook.lean` | As in Theorem 7 |
| Theorem 9 | A cover of the coefficients by boxes, each with its bound, gives a ceiling over all of them. | one cause, late entry, intervals | `cover_box`, `cover_outside`, `cover_outside_steps`, `cover_outside_box`, `cover_halving`, `cover_all`, `cover_baseline`, `cover_baseline_reached` | `SemiparametricCover.lean` | As in Theorem 7 |
| Theorem 10 | The trapezoid rule gives the likelihood of tied failures, and the integrals behind its slope, within `epsilon L`. | any number of ties, any first point | `ties_rule`; the ends `ties_ends`, both together `ties_together`, the slope `ties_means` | `SemiparametricExactTies.lean` | That the rounding of the sums stays below what is left for it, which the page says is not proven |

*The definitions.* The rows have what the page gives them: the steps that a unit entered before, ran through and may have failed in, the causes that it may have failed of, its covariates and its weight. A baseline is given by the chance to live past each step at the hazard ratio 1, or by the hazard gathered in each run.
In Theorem 5 the causes share the total hazard of a step by numbers that add up to 1, so that it can be infinite. In Theorems 3a and 3b a baseline is any curve of the gathered hazard of each cause, with jumps and smooth parts: all of them are followed on one clock, along which each has a rate, and at
one age they rise in fixed proportion.

*Not the page's proof.* Theorem 3, no lower peak: at the point between two others, with the weighted geometric means of the gathered hazards, each row's chance is at least the weighted geometric mean of its two chances, with hazards of 0 allowed. So no slope has to be bounded as a hazard goes to 0. Theorem 3b: leaving out the rises that no interval covers makes every
row at least as likely, and in a step of an interval the rest is one cause alone. Theorem 3a then moves each cause's hazard over the whole line at once, not stretch by stretch.

*Used from elsewhere.* The trapezoid rule on the line is `FrailtyTrapezoid.lean`, taken over as it is on the branch of `frailty.rst`.

*Tried against the package.* The largest difference as a share of the log-likelihood, on random data with weights, ties and one to three covariates, at random parameters:

| Likelihood | In the package | Samples | Difference |
| --- | --- | --- | --- |
| intervals, one cause, with and without entry (Theorems 1, 2 and 9) | `IntervalCoxPH` | 150 | 9e-16 |
| causes, one to three, with intervals and unknown causes (Theorems 3, 3a and 5) | `CoxPH`, full likelihood | 300 | 3e-15 |
| the same with late entry (Theorems 2, 3, 3b and 5) | the same | 300 | 3e-14 |
| the same with late entry and right truncation (Theorem 5) | the same | 300 | 9e-15 |
| proportional odds (Theorems 4 and 8) | `ProportionalOdds` | 100 | 6e-16 |
| proportional odds with late entry (Theorem 6) | `ProportionalOdds` | 200 | 8e-16 |
| exact ties (Theorem 10), beside the integral and the sum over all orders, and the slope | `CoxPH(tie_method="exact")` | 60 | 3e-14 |

And the conditions: that of Theorems 3a and 3b has the answer of the package's own check (`places_do_not_matter`) on all of 5,843 random data sets, but that with one cause alone the package says no where the cause of a failure is not recorded and Lean says yes, so the package claims less. On the 4,359 that meet it the fit keeps every one of the 12,944 steps that Theorems 3a and 3b ask for.
`npmle_existence` answers "does not exist" on exactly the data of Theorem 2 (a) in all of 5,666 samples with late entry and known ages, and in all of 3,173 where it answered "exists", with intervals and truncation on both sides, condition 1 held.

*Found wrong on the page.* Nothing.

*For any page.* `SemiparametricMeans.lean` has the inequalities for hazards between two others, `integral_fail` in `SemiparametricBaselines.lean` that the chance to fail is one less the chance to stay alive for any integrable hazard, and `cone_bounded` in `SemiparametricMixedBounds.lean` that numbers below which no `b . v` falls bound `b`, where 0 is the only direction with all of them at least 0.
