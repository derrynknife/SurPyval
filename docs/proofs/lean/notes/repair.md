# repair.rst in Lean

Files `Repair*.lean`. `RepairAges` has the ages, `RepairRows` the items, the rows and the likelihood. The theorems on existence are
proven for any `Rows` that are `Legal`, and `ofItems_legal` shows that the rows of items are, for Kijima I, Kijima II and ARA with any
memory; the last theorem named in a line is that of items.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The age at the start of a row is a polynomial in q, with no constant, no coefficient below 0 and a last one above 0; it rises, and its first two slopes are not below 0. | any item | `repair_age_kijimaI`, `repair_age_kijimaII`, `repair_age_ara`, `repair_age_first`, `AgeAt.strictMonoOn`, `AgeAt.repair_age_slopes` | RepairAges |  |
| Lemma 2 | At the best scale a group adds `P_i`, with no failure at most 0; the likelihood and `P` have the same peaks. | rows in groups | `group_le_zero`, `group_le_term`, `group_eq_term`, `scaled_le_profile`, `scaled_best`, `same_peaks`, `same_peaks_plain` | RepairProfile, RepairPeaks |  |
| Lemma 3 | `P` is strictly concave in the shape, with the slope `sum log u - N E[log t]`. | groups, each with a failure and a gap above 0 | `profile_slope`, `profile_strictConcave` | RepairProfile |  |
| Theorem 1 | G1 has a highest point exactly when no direction of the page's kind is there; it is then the only one, with no other peak and no other flat point. | Weibull, LogNormal, LogLogistic; Exponential and Rayleigh with a known shape; any covariates | `repair_g1_best`, `repair_g1_unique`, `repair_g1_no_other_peak`, `repair_g1_no_other_flat`, `repair_g1_held`, `repair_g1_lives` | RepairG1 (with RepairLine) |  |
| Theorem 2 | Tangents at several points, with weights whose slopes add up to 0, give a ceiling. | as Theorem 1 | `repair_g1_ceiling` | RepairG1 |  |
| Other lives (G1) | No best answer where the trend runs off, and no ceiling where some q stretches one life to every failure's gap and to none longer. | any life; the second for one that gathers; no covariates | `g1_trend_no_only`, `g1_trend_none`, `g1_no_ceiling_lives` | RepairG1Lives |  |
| Theorem 3 | ARA has a highest point exactly under the conditions of the page. | any memory, any covariates, ties; Weibull, Rayleigh | `repair_ara_weibull`, `repair_ara_rayleigh` | RepairNone (with RepairBest, RepairAra) |  |
| Lemma 4 | The edge has a highest point, is approached, and is the upper limit for old items; the closed form of `B` for Kijima I. | no tie, some item failed twice | `edge_has_best`, `edge_bounded`, `logLik_tendsto_edge`, `old_upper_limit`, `edge_height_kijimaI` | RepairKijima, RepairKijimaBest, RepairRayleighTies |  |
| Theorem 4 | Kijima I and II have a highest point exactly under the four conditions. | some item failed twice, any covariates | `repair_kijima_weibull` | RepairKijimaBest |  |
| Corollary | From the data alone: with 1 to 3 there is a highest point if `c* = 0` or `c* Δ > 0`. | some item failed twice, any covariates | `slope_from_edge`, `repair_best_of_shift` | RepairShift |  |
| Theorem 5 | The same where no item failed twice; the best repair is then perfect. | an item was watched after its failure | `repair_once_weibull`, `once_perfect`, `once_none` | RepairOnce |  |
| The Rayleigh life (Kijima) | A highest point exactly when the covariates do not separate; with ties, by the mean of `d` over the failures against `D`. | no tie, any covariates; ties, no covariates | `kijima_best_iff_rayleigh`; `ray_far`, `rayleigh_ties_best`, `rayleigh_ties_none`, `rayleigh_ties_equal` | RepairKijimaBest, RepairRayleighTies |  |
| Theorem 18 | An Exponential life: no dependence on q, a highest value exactly when the covariates do not separate, and its size. | any repair, ties | `logLik_exponential`, `repair_exponential`, `exponential_every_repair`, `exponential_height` | RepairNone |  |
| Other lives (they gather) | Each life of the page has members with a density at any time as high as asked for and a chance of passing it that stays above 0. | Normal, LogNormal, Logistic, LogLogistic, GumbelLEV, Weibull, Gamma, Gompertz, BirnbaumSaunders, InverseGaussian, ExpoWeibull, GeneralizedGamma, GeneralizedF | `gathers_normal`, `gathers_logNormal`, `gathers_logistic`, `gathers_logLogistic`, `gathers_gumbelLEV`, `gathers_weibull`; `gathers_gompertz`, `gathers_birnbaumSaunders`, `gathers_inverseGaussian`, `gathers_gamma`, `gathers_expoWeibull`, `gathers_generalizedGamma`, `gathers_generalizedF` | RepairLives, RepairGathers | The third thing that the page asks of a life that gathers, a chance of passing any earlier time that tends to 1. No proof uses it |
| Theorem 16 | If one age explains the data at some repair, the likelihood of a life that gathers has no upper limit. | ARA, Kijima I and II, no covariates, no tie | `repair_one_age_lives` | RepairLives |  |
| Theorem 17 (a) | A very old item: no upper limit where the first gaps that ended in a failure are the same and none is longer; so never a best answer for one item under Kijima I. | Kijima I and II, LogNormal, LogLogistic; ties too | `repair_old_logNormal`, `repair_old_logLogistic`, `repair_old_one_item` | RepairOldItems (with RepairOld) |  |
| Theorem 17 (b) | Where no item failed twice every parameter values have better ones. | the same lives; an item was watched after its failure | `repair_old_none` | RepairOldItems (with RepairOld) |  |
| Theorem 6 | Two peaks where the slope at the shape 1 has opposite signs at the perfect and the minimal repair; the data of the page have them. | ARA with any memory; Kijima I and II, some item failed twice or none; no covariates, no tie | `slope_at_one`, `best_shape_one`, `repair_two_peaks_ara`, `repair_two_peaks_kijima`, `repair_two_peaks_once`, `repair_two_peaks_data` | RepairTwoPeaks, RepairPeaksItems | The table of published data, whose numbers are a program's |
| Theorem 7 | One peak, and no other flat point, with a Rayleigh life. | Kijima I, ARA with memory 1; no covariates; ties too | `rayleigh_slope_once`, `zero_slope_rayleigh`, `repair_one_peak` | RepairPeaks |  |
| Theorem 20 | The best shape is 1 at no more than `2 k + 1` repairs above 0. | Kijima I, ARA with memory 1; no covariates, no tie | `repair_valleys` | RepairValleys |  |
| Lemma 5 | The slope of the best over the shapes. | groups, no tie | `repair_envelope`; at a held shape `profile_slope_repair`, with ties too | RepairEnvelope, RepairCells | A Weibull life with a tied failure, which has no maximum |
| Lemma 6 | What moves which way in a row. | one row | `repair_mean_falls_age`, `repair_mean_falls_shape`, `repair_chance_falls`, `repair_ratio_rises_age`, `repair_ratio_falls_shape`, `repair_mass_falls_shape`, `repair_mass_rises_age`, `repair_mass_falls_age`, `repair_ages_rise` | RepairMeans |  |
| Theorem 8 (1) | Bounds on the slopes in a cell, from the values at its ends; the cell from `q = 0` too. | groups; the means over the rows ask for every gap above 0 | `mean_le_of_bounds`, `mean_ge_of_bounds`, `cell_weight`, `cell_log`, `cell_growth`, `cell_growth_ratio`, `first_cell_low`, `first_cell_high`, `cell_failure`, `meanLog_eq`, `meanGrowth_eq` | RepairCells, RepairFirstCell, RepairCellsTies | That the two means are means of the rows' own, where a failure is tied (its row has the weight 0) |
| Theorem 8 (2) | The best shape is between two at which the slope has opposite signs. | groups | `cell_shape` | RepairCells |  |
| Theorem 8 (3) | A cell in which `p` rises, falls, or has a ceiling. | groups; ties too | `cell_rises`, `cell_falls`, `cell_ceiling`; `cell_rises_ties`, `cell_falls_ties`, `cell_ceiling_ties` | RepairCells, RepairCellsTies |  |
| Theorem 8 (4) | All cells together. | any function | `cells_ceiling` | RepairCells |  |
| Theorem 9 | The ceiling of the tail. | groups, no tie | `repair_tail_ceiling`, `lam_first`, `lam_later` | RepairTail |  |
| Theorem 10 | Which way the tail goes, and to what. | groups, no tie | `repair_tail_way`, `edge_height` | RepairWay, RepairHand | A Weibull life with a tied failure, which has no maximum |
| Theorem 15 | The tail of a Rayleigh life falls. | groups, ties too | `repair_tail_rayleigh` | RepairTail |  |
| Theorem 11 | Cells and tail together: a ceiling, no maximum, or a maximum. | groups; ties too | (1) `repair_two_together`, `tail_of_falls`, `tail_of_rises`, `repair_two_together_ties`; (2) `repair_rises_none`, `repair_rises_none_ties`; (3) `repair_falls_best`, `repair_falls_best_rayleigh` | RepairHand, RepairFirstCell |  |
| Theorem 14 | Rounding. |  |  |  | All of it: it is about the program, in the arithmetic that the page supposes |
| The height of the edges | The number that the code takes for the height of an edge is no less than it. | groups | `edge_ceiling`, `shape_ceiling` | RepairFar |  |
| Theorem 12 | ARI has a highest point exactly under the two conditions; it can have two peaks. | a power law and CoxLewis, any memory, any covariates | `repair_ari`, `repair_ari_plain`, `repair_ari_constant`; `repair_ari_two_peaks` | RepairAriItems (with RepairAri, RepairAriBest), RepairAriPeaks | A failure at age 0 under CoxLewis |
| Theorem 13 | A search in boxes, and the bounds outside the box. | ARI; Kijima I and II and ARA; covariates, groups | `repair_boxes`, `repair_boxes_ari`, `repair_boxes_age`; outside: `outside_large_power`, `outside_large_cox`, `outside_small_power`, `outside_small_cox`, `outside_coefficient`, `outside_coefficient_below`, `outside_large_shape`, `outside_small_shape` | RepairHand, RepairBoxes, RepairOutside, RepairFar | That the ranges of the search hold every value: Theorem 5 (a) of the page on the general prover |
| Theorem 19 | There is a bound on the peaks. |  |  |  | All of it so far. It quotes a theorem of Khovanskii; no code uses it |

**How the definitions differ from the page.** The likelihood has real values, and points at which a failure is at the age 0 are left out
of the parameters (`Rows.Dom`), but at the shape 1, where nothing depends on it. The page gives such a point `-oo` above the shape 1. Below
it the likelihood has no upper limit near by, so that no statement on a highest point differs. In Theorem 9 `V` is any number that no
`F(c) + |c| K / s` passes, in place of the highest of these. In Theorem 10 `c*` need not be the highest point of `F(c)`: any two numbers of
one sign that meet the three conditions will do. In Theorem 17 (a) no failure need be untied.

**Tried against the package.** `kijimaI`, `kijimaII`, `ara` and `logLik`, written out in Python as they stand in Lean, against the
log-likelihood of 168 fits of 24 random samples (Kijima I and II, ARA with the memories 1, 2 and all, and with a covariate Kijima I and
ARA with memory 1): the largest difference is 3e-14. The likelihood of ARI (`logLik` of `RepairAri`, a power law and CoxLewis, memory 1, 2 and all)
at 710 random parameters: 5e-15, and `-∞` at the same 250 others. `lifeLik` for a LogNormal and a LogLogistic life at 240: 1e-15. The bounds of
`RepairOutside` at 480 shapes that the package chose: the same but for the `1e-9` that it adds. `raySlope` and `slopeOne` against difference
quotients of `P`: 1e-9.

**Found wrong on the page.** Nothing so far.
