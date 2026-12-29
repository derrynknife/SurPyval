# growth.rst, Theorems 13 to 23

(Theorems 1 to 12 are in `growth.md`.)

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Theorem 20 | A LloydLipow has one best fit, only one, and no other peak; the log-likelihood is strictly concave; no fit is better than the one in hand by more than the greatest of three numbers. | failures and trials of two stages or more | `growth_line_best`, `growth_line_concave`, `growth_line_gap` | `GrowthStageLine` (`GrowthStageBinomial`) | the remark on climbs |
| Theorem 21 | A CrowAMSAADiscrete has a best fit exactly if some failure is after the first configuration and some before the last. | failures and trials of two configurations or more | `growth_discrete_best_iff` | `GrowthDiscretePower` | |
| The remark after it | The best can have a chance of 1. | 1 of 3, 2 of 2 | `growth_discrete_edge` | `GrowthDiscretePower` | |
| Theorem 22 | The logs of the chances; a ceiling over a triangle; a triangle without a model. | the same | `growth_discrete_logs`, `growth_discrete_ceiling`, `growth_discrete_nowhere` | `GrowthDiscreteCeiling` | |
| Below it, *beyond a rectangle* | Ceilings for small shapes, great shapes and small chances. | the same | `growth_discrete_small`, `growth_discrete_steep`, `growth_discrete_low` | `GrowthDiscreteCeiling` | |
| Theorem 23 | The squared error at the best scale is `Σ y² - e^(2 Q)`; `Q` is a convex function less a convex one; Theorem 6 holds for it, and for `InflectionS` Theorem 10. | values of 0 or above, not all 0, at times after 0 | `growth_squares`, `growth_squares_convex`, `growth_squares_ceiling`; `growth_squares_table`, `growth_squares_power`, `growth_squares_musa`, `growth_squares_steep`; `growth_squares_triangle`, `growth_squares_early`, `growth_squares_late` | `GrowthSquares` | |
| Below it, *existence* | There is a closest curve if some curve is closer than each limit; if some curve fits exactly; `InflectionS` can have infinitely many that do. | the same | `growth_closest_iff_limits`, `growth_closest_musa`, `growth_closest_inflection`; `growth_closest_exact`; `growth_inflection_many` | `GrowthSquaresExist` | what the limits are |
| Not on the page: what the code refuses by | No curve is the closest where the values are the same at every time, or (`CrowAMSAA`, `Duane`, `CoxLewis`) 0 before the last. | the same | `growth_level_none`, `growth_level_musa`, `growth_level_inflection`, `growth_last_none`, `growth_last_inflection` | `GrowthSquaresExist` | data with one time only |

Theorems 13 to 19a with 15a and 15b are not here yet.

**The definitions.** `stageProb` is the likelihood, a product of powers with `0 ^ 0 = 1`, so that chances of 0 and 1 have a value; `stageLik` is its log where it is not 0 (`Fit`). A best fit has the greatest likelihood of all models. `Pairs` are the pairs `(R, α)` with `α ≥ 0` and `R ≤ 1` that give every stage a chance: the triangle of
the page. In `GrowthDiscretePower` `T i` are the trials before configuration `i` (`T 0 = 0`), and there are `K + 2` configurations. In `GrowthSquares` `f` has the logs of the curve at each time, and `Q = sqC - sqD`. `IsClosest` is for any set of shapes and any curves; `curve` is the integral of the rate of growth.md, and
`inflCurve` the `cif` of the package with `a = 1`. The counts, and the numbers of failures, need not be whole.

**More than the page.** In Theorem 22 a multiple of the lower plane can be taken off for every configuration, not only for one without successes. Theorem 23 has the ceiling in the parameters that the code covers: `t^s` for the power law, from the shape 0 on, and `1 / s` for `MusaOkumoto`. Theorem 21 needs that there are two
configurations, as the page says at the head of the section: with one there is a best fit.

**Tried against the package.** On 149 random fits of a LloydLipow the greatest of the three numbers was `prove_line`'s, and none of 200 random models each was better. On 568 random samples `CrowAMSAADiscrete.fit` refused all of the 107 without the condition of Theorem 21, and fitted 451 of the other 461; the ten are those in which every trial
failed, which it refuses for themselves. On 3000 random triangles the log-likelihood was that of `Configurations` to 2e-14, and the ceiling to 5e-13. `Q` was that of `Closeness` to 2e-15 on 2400 random samples of six models. The least-squares fit refused the values of the last row of the table for the models named there.

**Not theorems.** Rounding, and that the covers end.

**Found wrong on the page.** Nothing.
