# other_measures.rst in Lean, the second half: Theorems 19 to 24, 27 to 29, 32 and 33, and Lemma D

The rest of the page is in `other_measures.md`. The data are any units; a count of `n` is `n` rows, or the weight of a pair or a row.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 19 | Lin and Ying's equations have a solution; one exactly if `A` has full rank; the solutions are the lowest points of the parabola; `P(β)` is `r' A⁻¹ r / 2` above its lowest value. | No unit fails at the age 0 | `hazards_solution` | `OtherMeasuresAdditiveHazards` | |
| After Theorem 19 | With a failure at the age 0 there can be none; with `A` of full rank there is one whatever the ages. | The page's three units; any | `hazards_none_at_zero`, `hazards_full_rank` | `OtherMeasuresAdditiveHazards` | `AalenAdditive`, a formula: `aalen_weights.md` |
| "`η(d; r) = E[(d + r N)⁺]`" | So it is, `N` standard normal. | `r > 0` | `rank_loss_is_mean` | `OtherMeasuresRankLoss` | |
| Theorem 20 | The smoothed Gehan loss has a lowest point exactly if there is no direction in which every failure has the lowest value among all units and some unit a higher one; there is then exactly one, and it is the only point with a slope of 0; with such a direction the loss falls along it from every point. | Any with a failure, no covariate nor mix of them constant, `Γ` positive definite, any weights above 0 | `rank_lowest` | `OtherMeasuresRankLoss` | |
| After Theorem 20 | A climb, downhill, reaches it from any start. | The same | `rank_climb` | `OtherMeasuresRankLoss` | The steps are those of Theorem 4 of the first page: halved until they gain a quarter |
| Theorem 21 | With `κ ≤ 2.5·10⁻⁵` and no pair with `|d| / r > 1 / (1000 κ)` the loss is nowhere lower than at the point by more than `0.51 U' H⁻¹ U`. | The same | `rank_ceiling`, `rank_slopes` (`U` and `H` are the slope and the second derivative) | `OtherMeasuresRankCeiling` | |
| "Log-rank weights" | With the direction of Theorem 20 the smoothed equations have no root, whatever weights above 0 the pairs have. | Such data | `rank_no_root` | `OtherMeasuresRankLoss` | |
| Theorem 22 | If the additive covariates with a constant span exactly the functions of the group, `CoxAalen`'s equations are the slope of the log partial likelihood stratified by the groups, with Breslow's rule. | Any rows, late entry too | `groups_equation`, `groups_fit_is_mean` | `OtherMeasuresCoxGroups` | |
| After Theorem 22 | They hold exactly at a best answer of it; when there is a root and when one; and one covariate with the values 0, 1 and 2 makes no groups. | The same | `groups_root`, `groups_not_by_number`; the ceiling is `ceiling_within_strata` of `cox.md` | `OtherMeasuresCoxGroups` | The six units with several roots, which were computed |
| Theorem 23 | A level has a best answer exactly if some `l` has `-c ≤ l ≤ a` and `∑ l x = g`; for any such `l` `G ≥ ∑ l y` everywhere, and for the best one the lowest value is `∑ l y`; the answer is the only one if the `x_i` with `-c_i < l_i < a_i` have full rank. | Any, `a, c ≥ 0` | `quantile_level`, `quantile_dual_best`, `quantile_only` | `OtherMeasuresQuantile` | |
| After Theorem 23 | The median of 1, 2, 3 and 4 is any number from 2 to 3. | Those | `quantile_four` | `OtherMeasuresQuantile` | |
| Theorem 24 | While no two residuals change places a round is `M γ + m`, so that the solutions there are those of `M γ + m = γ` that lie on the piece; there are finitely many pieces. | Any, ties too | `buckley_round`, `buckley_pieces`, `buckley_slopes` (the line is that of least squares) | `OtherMeasuresBuckleyJames` | |
| After Theorem 24 | There can be no solution, and many. | Four units without one; three with every `γ < 0` | `buckley_none`, `buckley_many` | `OtherMeasuresBuckleyJamesExamples` | The page's two examples, whose logs are not fractions: computed |
| Theorem 27, the first half | The ages `u + b z` have the line `(u + b U, b B)`, for either direction, and the three ratios have neither `u` nor `b` in them; through the origin too. | Positions and points by the order of the rows and which of them failed | `pivot`, `pivot_ratios`, `pivot_ray` | `PlotPivot` (written before) | |
| Theorem 27, the plans | In the three plans the ages of failure move with all ages and rise, and the numbers on test are set beforehand; the ages of the data are `u + b z` with `z` a sample from `(0, 1)`, and the ratios are those of `z`. | A plan: at each stage the first of the units on test fails and a draw that does not look at the ages takes others away | `line_moves_XY`, `line_moves_YX`, `Plan.running_card`, `typeII_order`, `ratios_of_standard` | `OtherMeasuresPlans`, `OtherMeasuresPivotLaw` | |
| Theorem 27, the interval | Each ratio of the data is below the `j`-th smallest of `m` simulated ones with a chance of exactly `j / (m + 1)`, for every `m` and `j`. | The three plans; positions set beforehand for each stage, that do not fall and are not all the same; `z` with a density | `plot_exact_XY`, `plot_exact_YX`, `exact_rank`, `below_jth`; `exact_of_stretches` with `ray_stretches` (through the origin) | `OtherMeasuresPlans`, `OtherMeasuresExact` | |
| "From the pivot to the bounds" | `U - v B ≤ z` says the same as `(U - z) / B ≤ v`. | `B > 0` | `chance_from_ratio` | `OtherMeasuresPivotLaw` | "Where it does not hold" and "What the package does": examples and remarks |
| Theorem 28 | The slope by y on x is `r²` times that by x on y; the same exactly if the points are on a line; through the origin too. | A plot that rises | `slope_two_ways`, `slope_two_ways_eq`, `ray_two_ways` | `PlotPivot` (written before) | |
| Lemma D | `κ j / n ≤ p_j ≤ 1 - κ (R - j + 1) / R`, with `κ = 1 / e`, `1 / 2` and `orderKappa A B`. | Any units without two failures at one age; Kaplan-Meier without a last failure at 1; `A < 1`, `A + B > 0` | `positions_nelson`, `positions_kaplan`, `positions_order`, `orderKappa_range`; for data `positions_agree`, `onTest_order`; Fleming-Harrington is `fleming_same` | `OtherMeasuresPositions`, `OtherMeasuresPlotData`, `OtherMeasuresLeastTruth` | |
| Theorem 29 | With probability 1 the place and the spread of the line go to `u` and `b` for both directions, and the correlation to 1. | The four cases; each rule of Lemma D; the seven families | `families_plot` (cases 1, 3, 4), `families_plot_type2` | `OtherMeasuresTame`; the proof is `OtherMeasuresPlotTruth`, `OtherMeasuresPlotStar`, `OtherMeasuresLine` | "If the family is wrong", a remark |
| After Theorem 29 | The same for the Exponential and the Rayleigh, through the origin. | The same | `ray_plot`, `ray_plot_type2` | `OtherMeasuresTame` | |
| Theorem 32, the first claim | The best answers for `u + b z` are `(u + b U, b B)` for the best answers `(U, B)` for the `z`: none for the one exactly if none for the other, and as many. | Any rows, chances and weights by the order of the rows and which of them failed | `best_answers_move` | `OtherMeasuresLeastPivot` | |
| Theorem 32, there is one | For the three plans with two failures or more there is a best answer; they are a closed and bounded set, and just one of them has the least spread and of those with it the least place. | Any chances that rise, from above 0 to below 1, set beforehand for each stage, and weights above 0; the package's are such (`plan_heights`) | `plan_best_exists`, `least_attained` | `OtherMeasuresLeastPivot`, `OtherMeasuresLeastRule` | |
| Theorem 32, the intervals | They are exact for that answer. | The same | `least_exact`, with `least_moves` and `pick_meas` (the answer is a measurable function of the ages, which the page takes for granted) | the same | |
| Theorem 32, the Exponential and the Rayleigh | The same with `b` alone. | The same | `ray_plan_best_exists`, `ray_least_stretches`, `ray_least_exact` | `OtherMeasuresLeastPivotRay` | |
| "Other measures" | The rule moves with the ages for any sum for which matched members are in the same order. | What `Chooses` asks | `pick_moves` | `OtherMeasuresLeastPivot` | That the likelihood and the spacings are such |
| Theorem 33 | With probability 1 there is a best answer from some `n` on, and every choice of one goes to `(u, b)`; so does every choice of members with `S / n → 0`. | The four cases; the seven families; a unit taken off at the age 0 too | `least_to_truth` (cases 1, 3, 4), `least_to_truth_type2` | `OtherMeasuresLeastTruth`; the proof is `OtherMeasuresTruth`, `OtherMeasuresTruthCounts`, `OtherMeasuresTruthSample` | |
| After Theorem 33 | The same for the Exponential and the Rayleigh. | The same | `least_to_truth_ray`, `least_to_truth_ray_type2` | the same | |

Cases 1, 3 and 4 of Theorems 29 and 33 are one: `C = ⊤` (`complete_sees`), `C = L` (`stopped_sees`), and any `C`. In case 2 there is such an end (`ends_exist`). That the laws of the nine families have a density, and which, is `OtherMeasuresBases`
(`member_law`, `member_law_ray`, `exponential_base`, `rayleigh_base`).

Where the proofs are not the page's: the theorem of Glivenko and Cantelli is not used, as the counts at the ages of a grid are enough; the two tails of Theorem 29 are bounded by `Q² ≤ M (1 / √p + 1 / √(1 - p))` in the place of an integral; its last
step asks only that the sums about the means stay between two numbers above 0, so that case 2 needs no parts of the sequence; and a ratio has no single value because the sets on which it has one, moved or stretched, would be too many of one size.

The duality of linear programmes is not quoted for Theorem 23: a lowest place is found among those at which enough rows lie on the plane, and the dual there
by a plane between a point and a closed bounded convex set. Of others: `CoxSamples.lean` for Theorem 22; Theorem 4 of the first page (`climb_converges`).

## Definitions to compare

- `lhs`, `rhs` (`A`, `b`; time from the age 0, a unit at risk up to its own age), `parabola`.
- `Pairs`, `d`, `r`, `eta`, `Pairs.loss`, `Pairs.Bad` (the direction), `Pairs.Vary`, `slope`, `bend`. A pair with the same covariates adds a constant here.
- `MakeGroups`, `IsFit` (least squares at an age over ALL units at risk, with the weights `n e^(β' Z)`), `aalenEquation`.
- `Level`, `Level.G`, `Level.Dual`.
- `Data`, `surv` (Kaplan-Meier; the largest residuals count as failures), `imputed`, `slopes`, `round`, `SameOrder`.
- `Fails`, `onTest`, `hazard`, `chance` (Nelson-Aalen; by ages `hazard_by_age`), `seenAges` (the points of Theorem 33), `Sample`, `EndsAt`, `BestOver`, `GoesToTruth`. The ages are on the scale of `y`, the log age for the families of the log.
- `kaplan`, `order` and `Rule`, `points`, `placeOf` (`Q`), `member`, `LineGoes`, `RayGoes`.
- `Plan` (with `complete`, `typeII`, `progressive`), `pointAge`, `Sits`, `Draws`, `Exact`, `IsJth`; `Heights`, `planChance`, `LeastBest`, `leastPlace`, `leastSpread`.

## Tried against the package

By lines written from these definitions, 60 random samples (8 to 19 units, one or two covariates, ties, censoring): `A` to `1e-15` and the equations at the fit to
`5e-15`; `smoothed_gehan`'s slope and second derivative to `1e-14`, and none of 2,320 places near 58 fits lower than the ceiling of `rank_aft_gap`; the imputed ages
of Buckley and James to `2e-15`, with counts, and both small examples; at 397 levels of `QuantileRegression` the gap to the dual is within `7e-15` of 0.

300 random samples (3 to 30 units, censored at random, no ties): the positions of `plotting_positions` by Nelson-Aalen, Fleming-Harrington, Kaplan-Meier and every pair `(A, B)`, and the points of `how="MSE"`, are those of these definitions to `2e-16`, and
no position is outside of Lemma D's bounds with the `κ` above. 25 Gumbels by `how="MSE"` on samples that end at a failure, and on the same ages moved and stretched: the fits match to `3e-5`, which is the search's own accuracy. 60,000 progressive
samples of 12 units with 5 failures, against 9 simulated ones each: the three ratios of the line are below the 1st, 5th and 9th smallest in 0.099 to 0.101, 0.499 to 0.501 and 0.899 to 0.900 of them. A Weibull `(5, 2)` with random censoring: by 10,000 units
both lines and least squares are within 0.05 of it.

## Wrong on the page

Theorem 19 said that there always is a solution. A failure at the age 0 comes before any time at risk, and with it there can be none (`hazards_none_at_zero`). The page
now has the condition and the example.
