# other_measures.rst in Lean, the second half: Theorems 19 to 24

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

The duality of linear programmes is not quoted for Theorem 23: a lowest place is found among those at which enough rows lie on the plane, and the dual there
by a plane between a point and a closed bounded convex set. Of others: `CoxSamples.lean` for Theorem 22; Theorem 4 of the first page (`climb_converges`).

## Definitions to compare

- `lhs`, `rhs` (`A`, `b`; time from the age 0, a unit at risk up to its own age), `parabola`.
- `Pairs`, `d`, `r`, `eta`, `Pairs.loss`, `Pairs.Bad` (the direction), `Pairs.Vary`, `slope`, `bend`. A pair with the same covariates adds a constant here.
- `MakeGroups`, `IsFit` (least squares at an age over ALL units at risk, with the weights `n e^(β' Z)`), `aalenEquation`.
- `Level`, `Level.G`, `Level.Dual`.
- `Data`, `surv` (Kaplan-Meier; the largest residuals count as failures), `imputed`, `slopes`, `round`, `SameOrder`.

## Tried against the package

By lines written from these definitions, 60 random samples (8 to 19 units, one or two covariates, ties, censoring): `A` to `1e-15` and the equations at the fit to
`5e-15`; `smoothed_gehan`'s slope and second derivative to `1e-14`, and none of 2,320 places near 58 fits lower than the ceiling of `rank_aft_gap`; the imputed ages
of Buckley and James to `2e-15`, with counts, and both small examples; at 397 levels of `QuantileRegression` the gap to the dual is within `7e-15` of 0.

## Wrong on the page

Theorem 19 said that there always is a solution. A failure at the age 0 comes before any time at risk, and with it there can be none (`hazards_none_at_zero`). The page
now has the condition and the example.
