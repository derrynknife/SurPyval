# repair.rst in Lean

Files `Repair*.lean`. `RepairAges` has the ages, `RepairRows` the items, the rows and the likelihood. The theorems on existence are
proven for any `Rows` that are `Legal`, and `ofItems_legal` shows that the rows of items are, for Kijima I, Kijima II and ARA with any
memory; the last theorem named in a line is that of items.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The age at the start of a row is a polynomial in q, with no constant, no coefficient below 0 and a last one above 0; it rises, and its first two slopes are not below 0. | any item | `repair_age_kijimaI`, `repair_age_kijimaII`, `repair_age_ara`, `repair_age_first`, `AgeAt.strictMonoOn`, `AgeAt.repair_age_slopes` | RepairAges | |
| Lemma 2 | At the best scale a group adds `P_i`, with no failure at most 0. | rows in groups | `group_le_zero`, `group_le_term`, `group_eq_term`, `scaled_le_profile`, `scaled_best` | RepairProfile | "The two have the same peaks", which Theorems 6 and 19 use |
| Lemma 3 | `P` is strictly concave in the shape, with the slope `sum log u - N E[log t]`. | groups, each with a failure and a gap above 0 | `profile_slope`, `profile_strictConcave` | RepairProfile | |
| Theorem 3 | ARA has a highest point exactly under the conditions of the page. | any memory, any covariates, ties | `repair_ara_weibull`, `repair_ara_rayleigh` | RepairNone (with RepairBest, RepairAra) | |
| Lemma 4 | The edge has a highest point, is approached, and is the upper limit for old items. | no tie, some item failed twice | `edge_has_best`, `edge_bounded`, `logLik_tendsto_edge`, `old_upper_limit` | RepairKijima, RepairKijimaBest | The closed form of `B` for Kijima I without covariates |
| Theorem 4 | Kijima I and II have a highest point exactly under the four conditions. | some item failed twice, any covariates | `repair_kijima_weibull` | RepairKijimaBest | |
| Corollary to Theorem 4 | | | | | Not done yet |
| Theorem 5 | The same where no item failed twice; the best repair is then perfect. | an item was watched after its failure | `repair_once_weibull`, `once_perfect`, `once_none` | RepairOnce | |
| The Rayleigh life (Kijima) | A highest point exactly when the covariates do not separate. | no tie | `kijima_best_iff_rayleigh` | RepairKijimaBest | The sentences on ties |
| Theorem 18 | An Exponential life: no dependence on q, a highest value exactly when the covariates do not separate, and its size. | any repair, ties | `logLik_exponential`, `repair_exponential`, `exponential_every_repair`, `exponential_height` | RepairNone | |
| Lemma 5 | The slope of the best over the shapes. | groups, no tie | `repair_envelope`; at a held shape `profile_slope_repair`, with ties too | RepairEnvelope, RepairCells | |
| Lemma 6 | What moves which way in a row. | one row | `repair_mean_falls_age`, `repair_mean_falls_shape`, `repair_chance_falls`, `repair_ratio_rises_age`, `repair_ratio_falls_shape`, `repair_mass_falls_shape`, `repair_mass_rises_age`, `repair_mass_falls_age`, `repair_ages_rise` | RepairMeans | |
| Theorem 8 | Cells: bounds, the best shape between two, a rise, a fall or a ceiling, and all of them together. | groups, no tie | (1) `mean_le_of_bounds`, `mean_ge_of_bounds`, `cell_weight`, `cell_log`, `cell_growth`, `cell_growth_ratio`, `meanLog_eq`, `meanGrowth_eq`; (2) `cell_shape`; (3) `cell_rises`, `cell_falls`, `cell_ceiling`; (4) `cells_ceiling` | RepairCells | Parts 2 to 4 for data with ties and a Rayleigh life |
| Theorem 9 | The ceiling of the tail. | groups, no tie | `repair_tail_ceiling`, `lam_first`, `lam_later` | RepairTail | |
| Theorem 10 | Which way the tail goes, and to what. | groups, no tie | `repair_tail_way`, `edge_height` | RepairWay, RepairHand | |
| Theorem 15 | The tail of a Rayleigh life falls. | groups, ties too | `repair_tail_rayleigh` | RepairTail | |
| Theorem 11 | Cells and tail together: a ceiling, no maximum, or a maximum. | groups | (1) `repair_two_together`, `tail_of_falls`, `tail_of_rises`; (2) `repair_rises_none`; (3) `repair_falls_best` | RepairHand | (3) for data with ties and a Rayleigh life |
| Theorem 13 | A search in boxes. | any function with values down to `-oo` | `repair_boxes` | RepairHand | The bounds outside the box, under the theorem |
| Theorems 1, 2, 6, 7, 12, 14, 16, 17, 19, 20 | | | | | Not done yet |

**How the definitions differ from the page.** The likelihood has real values, and points at which a failure is at the age 0 are left out
of the parameters (`Rows.Dom`), but at the shape 1, where nothing depends on it. The page gives such a point `-oo` above the shape 1. Below
it the likelihood has no upper limit near by, so that no statement on a highest point differs. In Theorem 9 `V` is any number that no
`F(c) + |c| K / s` passes, in place of the highest of these. In Theorem 10 `c*` need not be the highest point of `F(c)`: any two numbers of
one sign that meet the three conditions will do.

**Tried against the package.** `kijimaI`, `kijimaII`, `ara` and `logLik`, written out in Python as they stand in Lean, against the
log-likelihood of 168 fits of 24 random samples (Kijima I and II, ARA with the memories 1, 2 and all, and with a covariate Kijima I and
ARA with memory 1): the largest difference is 3e-14.

**Found wrong on the page.** Nothing so far.
