# cox.rst in Lean

Files that begin with `Cox`. The data are those of the page: rows (`Rows`) with covariates, a stratum, an age after which and an age up to
which each is watched, and whether it failed there; weights above 0 for Breslow's and Efron's ties, none for the two others. A count of `n` is
`n` equal rows. Any number of rows, covariates and strata, any ties, any late entry. "Any" below means these.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| "Exact ties", the chance | The term's integral is the chance that all deaths come before all survivors, for independent exponential lives with the rates `e^η`. | Any event with a survivor | `comesFirst_is_chance` | `Exact` | |
| "With one death all four are the same" | So they are, without weights. | Any | `one_death_same`, `one_death_exact` | `Events`, `Exact` | |
| Theorem 1 | The log partial likelihood is concave; the term of an event does not change along a direction that is level there, and has a second derivative below 0 everywhere along any other. | Any | `cox_concave`, `cox_level_or_bends` | `Rows` | |
| Lemma D | `Var f ≤ E(f'² / U'')` under the density `e^(-U)`. | Any `U` with `U'' > 0` whose slope is below 0 somewhere and above 0 somewhere, any bounded `f`; the page's are such | `cox_variance` | `Variance` | |
| Lemma E | A term does not fall along a direction that never falls at its event, goes to `-∞` along any other, and has an upper bound that does not depend on the coefficients. | Any | `cox_rises_or_falls` | `Rows` | |
| "`L` is a linear space and lies in `N`" | So it does. | Any | `cox_level_space` | `Rows` | |
| Theorem 2 | There is a best answer exactly if every direction that never falls is level; the best answers are one of them plus all level directions; there is only one exactly if only 0 is level; if not there is none, and the likelihood rises for ever along each direction that never falls and is not level, from any coefficients. | Any | `cox_best_answers` (`Answers` says the four) | `Rows` | |
| After Theorem 2 | Only 0 is level exactly if the differences of rows in one risk set, of all events together, span the space of the coefficients. | Any | `cox_level_span` | `Rows` | |
| "It is not enough that the covariates have full rank" | For the page's three units the likelihood is the same at every `β`. | Those | `ties_full_rank_is_not_enough` | `Ties` | |
| Theorem 3 (a) | Efron's ties have a best answer, or only one, exactly when Breslow's have, whatever the weights of either. | Any | `ties_efron_breslow` | `Ties` | |
| Theorem 3 (b) | The same of the exact ties and Kalbfleisch and Prentice's. | Any | `ties_exact_kalbfleisch` | `Ties` | |
| Theorem 3 (c) | A best answer, or only one, with the exact ties gives the same with Breslow's. | Any | `ties_exact_gives_breslow` | `Ties` | |
| Theorem 3 (d) | Neither holds the other way round: the page's four units and its two units. | Those | `ties_four_units`, `ties_two_units` | `Ties` | |
| Theorem 3 (e) | With no two failures of a stratum at one age the conditions of all four are the same, and without weights the likelihoods too. | Such | `ties_none` | `Ties` | |
| Theorem 4, its proof | Theorem 2 holds of every sum over events of terms in the page's form, with any shares above 0, of their own at each event. | Any | `fits_shared` | `Fits` | |
| Theorem 4, by cause | There is a best answer for all causes exactly if each cause has one, and Theorem 2 holds for each. | Any | `fits_by_cause` | `Fits` | |
| Theorem 4, `FineGray` | Theorem 2 holds with the units that failed of another cause kept at risk; their weights `G(t-) / G(x-)` are above 0 without any condition where nobody enters late, `G` from the stratum or from all. | Any | `fits_fine_gray`, `fits_fine_gray_weights`, `fits_gone_at_risk` | `Fits` | With late entry the weights are supposed above 0 where they are needed, as the code asks |
| Theorem 4, matched sets | Theorem 2 holds for the sets with a case and a control; with `exact` a set without a control has the term 0. | Any | `fits_matched_sets`, `fits_set_without_control` | `Fits` | |
| Theorem 4, case-cohort samples | Theorem 2 holds for `prentice`, `lin-ying`, `barlow` and `borgan-ii`; for `prentice` a case from outside is at risk at its own event alone. | Any such sample | `samples_case_cohort`, `samples_outside_alone` | `Samples` | |
| Theorem 4, `CoxAalen` | The slope is 0 exactly at a best answer, so there is a root exactly if `N = L`, and one exactly if `L = {0}` as well. | Any groups | `samples_aalen_root`, `samples_aalen` | `Samples` | That the equations are this slope is Theorem 22 of the page on the fits by other measures, which is not used or shown here |
| Theorem 5 | Self-Prentice's form has a best answer exactly if `A(d) < 0` for every `d` that is not in `L`; the best answers are one of them plus all of `L`; it goes to `+∞` where `A(d) > 0`. | Any cases, with a subcohort at risk at each, any weights | `subcohort_answers`, `subcohort_best_iff`, `subcohort_ends`, `subcohort_enough` | `Subcohort` | |
| After Theorem 5 | The page's eight units: the last row of its table, its sum 0, and that there is no best answer. | Those | `subcohort_eight_row`, `subcohort_eight` | `Subcohort` | |
| Theorem 6 | `ℓ - P` has a best answer exactly if every free direction that never falls is level, so always where every column is penalised; and at most one if `L ∩ F = {0}` and `α < 1`, or if `L = {0}`. | Any; a penalty by columns or by groups | `penalised_some`, `penalised_every_column`, `penalised_unique` | `Penalty` | |
| Theorem 6, "there can be more if not" | A covariate given twice: with the lasso alone a whole segment is best, with any ridge the two are equal; and data with two best answers. | Any such; two units | `penalised_twice`, `penalised_twice_ridge`, `penalised_more_than_one` | `Penalty` | |
| Theorem 7 | If `y = λ ρ < 1` there is one best answer, and the likelihood is nowhere more than `(y + (1 - y) log(1 - y)) / ρ²` above its value where the search stopped. | Any, not with exact ties; the sums of Theorem 4; Self-Prentice's form | `ceiling_rows`, `ceiling_ties`, `ceiling_shared`, `ceiling_subcohort` | `Ceiling` | |
| After Theorem 7 | The same with `ρ` over the pairs of rows of one stratum, as the code has it for `CoxAalen` in groups. | Any, not with exact ties | `ceiling_within_strata`, `ceiling_at_risk` | `Ceiling` | |
| Theorem 8 | With exact ties the number of Theorem 6 of "Proofs That a Fit Has a Solution" is a ceiling, and there is a best answer. | Any | `exact_fit_in_hand` | `ExactFit` | How near the slopes are is Theorem 10 of `semiparametric.rst`: here `ρ` is any bound on their errors |
| "What the code asks" | The code's "strict" is "not level" where the conditions hold; asking the kept columns is asking all; the information at any `β` is level in the same directions; the linear programme's sum for Self-Prentice tells the directions outside `L`; the series for a small `y` is no lower. | Any | `code_strict`, `code_no_survivor`, `code_columns_kept`, `code_information`, `subcohort_code`, `ceiling_small` | `Code`, `Subcohort`, `ExactFit` | The rounding of all these |

Of others: Theorem 6 of the first page (`fit_gap`, `fit_ball_highest`). Lemma A of `semiparametric.rst` is not used: `exists_highest` in `CoxHill.lean`
says what is needed, with level directions.

Not in Lean: what the page says it does not prove; what was computed (0.467 for the eight units by `prentice`, the counts of samples).

## Definitions to compare

- `Event`: the deaths `D` and the survivors `S`; `Rows.events`: each stratum with an age at which something failed in it; `Rows.atRisk`: `start < t ≤ age`.
- `breslow`, `efron`, `kalbfleischPrentice` (the groups of `m` rows by `powersetCard`), `exactTies` (the log of `comesFirst`; 0 without a survivor), `tieTerm`, `Rows.logLik`.
- `LevelAt`, `NeverFallsAt`, `Level`, `NeverFalls`: the page's words. `Best`: no place is higher. `Answers`: the four statements of Theorem 2.
- `grayEvent`, `fineGray`, `watched` (`G(t-)`, a censoring at an age counted against all that are watched up to it, the failures there too); `prentice`, `linYing`, `barlow` and their weights; `equation`.
- `pseudo`, `lead` (`A`), `Still` (`L`). `penalty`, `Free`.
- `Stopped`: `g` is the slope and `I` minus the second derivative, by the derivatives along every line; `I⁻¹ = K Kᵀ`. `Spread`: a bound on `uᵀ Kᵀ (z i - z j)`.

## Tried against the package

By lines written from these definitions. 150 random samples (4 to 10 rows, one or two covariates, ties, late entry, strata, counts), four ways of ties: the
likelihood agrees with `neg_ll_of` to `8e-14` (the exact ties in fractions); with one covariate the 592 fits refuse exactly where a direction never
falls and is not level; none of 27,000 places near a fit is above its `maximum_gap`. The slope of the function here is 0 to `1e-9` at the answers of 212
case-cohort fits (`prentice`, `lin-ying`, `barlow`, `self-prentice`), of 180 fits to matched sets and of 80 by `FineGray` with ties. None of 300 places
near each of 50 penalised fits (lasso, both, ridge; by columns and by groups) is higher.

## Wrong on the page

Nothing in a theorem. The page said that there is no ceiling for `CoxAalen`, which the package has where the additive covariates make groups;
it now says so, and the ceiling is `ceiling_within_strata`.
