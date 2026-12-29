# nonparametric.rst in Lean

Read: READY at ae82d1922 (Theorems 12 to 17) and 4dc705184 (18, 20, 34, 38, 42); Theorems 8 and 32 are with a reader; the others were read before

Theorems 22 to 26 and 29 to 31 are in [`nonparametric_g.md`](nonparametric_g.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | There are points as the page chooses them, and for every distribution there are masses on them that give no row a lower chance. | Rows that say "in this set", sets that can be measured in any space; no truncation | `exists_points`, `masses_enough` | `MassesOnSets.lean` | |
| Theorem 1 | There is always a best answer, with masses on those points. | The same, no set empty | `exists_setBest` | `MassesOnSets.lean` | |
| Theorem 2 | The log-likelihood is concave; from anything less likely than another distribution every step towards that one gains; each row's chance is the same at every best answer; and whatever gives the rows those chances is a best answer. | The same | `log_setLik_concave`, `no_lower_peak`, `same_chances`, `best_of_same_chances` | `MassesOnSets.lean` | |
| Theorem 3 | From any fit that gives every row a chance, every distribution is at most `exp(max G - N)` times as likely; the largest `G` is at one of the points, never below `N`, and is `N` exactly at a best answer. | The same | `ceiling`, `log_ceiling`, `gain_le_of_points`, `exists_gain_ge`, `best_iff_gain` | `MassesOnSets.lean` | |
| Theorem 4 | The EM never falls, and after `t` steps it is within `N / (t + 1) * sum p* log(p* / p0)` of the best; from equal masses on `K` points within `N log K / (t + 1)`. | The same, masses above 0 at the start | `em_never_falls`, `em_rate`, `em_rate_equal` | `EM.lean` | |
| Theorem 5 | For one lifetime each innermost interval has the same mass at every best answer, and a best answer has no mass elsewhere. | Ranges of ages; no truncation | `turnbull_unique`, `no_mass_outside`, `innermost_eq` | `MassesOnSets.lean` | |
| Theorem 6 | Of all distributions there is a best one exactly if the Kaplan-Meier estimate is above 0 at every entry; then every distribution with that curve is one; at every best answer the share of those left that fails at a failure age is `d / r`. | Failures at known ages and units still running, late entry | `kaplan_meier_iff`, `kaplan_meier_iff_plain`, `kaplan_meier_best`, `exists_kaplan_meier`, `best_shares`, `lik_near`, `lik_lt_of_no_best` | `KaplanMeier.lean` | |
| Theorem 7 | The same with causes and the Aalen-Johansen incidences. | Failures of one known cause each | `aalen_johansen_iff`, `aalen_johansen_best`, `exists_aalen_johansen`, `best_cause_shares` | `AalenJohansen.lean` | |
| Theorem 8 | With several states, every process with the Aalen-Johansen transition probabilities is a best answer among all processes whose next move depends on the state and the time alone; and there always is one, with no condition. | Spells in the states, each given its state at its start: a move to another state at a known time, or still there; any entries, weights and ties | `aalen_johansen_states_best`, `exists_aalen_johansen_states` | `NonparametricStates.lean` | |
| Theorem 9 | If every closed set that is not empty meets every window, there is a best answer; and masses with a likelihood of `d > 0` or more are a closed and bounded set, on which every window has a mass above some number above 0. | Any supports in any windows | `exists_windowBest`, `level_compact` | `Windows.lean` | |
| Theorem 10 | There is no best answer exactly if some gap lies in a support that is wholly before another support; if there are gaps and none of that kind, there are two best answers. | Late entry, any censoring | `late_no_best_iff`, `late_not_unique` | `WindowsOneSided.lean` | |
| Theorem 11 | There is a best answer exactly if in every block every closed set of failures that is not empty meets every window of the block; and only one exactly if there is one block. | Failures at known points, any windows | `exact_windowBest_iff`, `exact_unique_iff`, `exact_proportional` | `ExactWindows.lean` | |
| Theorem 12 (i) | After any number of the page's steps the upper bounds of the likelihood are the same. | Any supports in any windows, on finitely many pieces | `leave_out_bound` | `NonparametricLeaveOut.lean` | |
| Theorem 12 (ii) | If the new rows have no best answer, neither have the old. | The same | `leave_out_none` | `NonparametricLeaveOut.lean` | |
| Theorem 12 (iii) | If the new rows have one, so have the old, provided that each old support holds the support of a new row, or a piece that lies in no window of an old row whose support is less than its window. | The same | `leave_out_some` | `NonparametricLeaveOut.lean` | |
| Theorem 12 (iv) | The old rows have none if some row with its support equal to its window has it on pieces of which each lies in a window, and none in a support, of the rows whose support is less than their window. | The same | `leave_out_never` | `NonparametricLeaveOut.lean` | |
| Theorem 13 | With `v = 1` the page's rows have no best answer, with `v = 30` they have one. | The page's four rows on four pieces | `counts_decide_none`, `counts_decide_some` | `NonparametricFourPieces.lean` | |
| Theorem 14 (i) | Masses with no slope above 0 are a best answer, and every peak is one. | Windows open on one side, supports that are runs of pieces | `one_sided_flat_best`, `one_sided_top_best` | `NonparametricOneSided.lean` | |
| Theorem 14 (ii) | Any numbers `y` that meet the page's condition give a ceiling, `sum n g(y)`; and what the code does to `y` makes them meet it. | The same | `one_sided_ceiling`, `one_sided_scaled` | `NonparametricOneSided.lean` | |
| Theorem 14 (iii) | At the masses of (i) the odds of living past the support meet the condition, and the ceiling is the likelihood. | The same | `one_sided_odds_meet`, `one_sided_ceiling_eq` | `NonparametricOneSided.lean` | |
| Theorem 15 | Every peak is a best answer; and in one block no masses are better by more than the page's sum over the pieces. | Failures at known pieces, any windows; for the ceiling runs of pieces | `exact_top_best`, `exists_row_across`, `exact_ceiling` | `NonparametricExactPeaks.lean` | |
| Theorem 16 | The page's first masses are a peak, higher than all others near them, and its second masses are better. | The page's 19 units on four pieces | `two_peaks` | `NonparametricFourPieces.lean` | |
| Theorem 17 | A step of the EM with truncation never falls (any windows); under the page's conditions the likelihood goes to its highest value, and every limit of the masses is a best answer. | Windows open on one side, or failures at known pieces; the condition of Theorem 9; masses above 0 at the start | `window_em_never_falls`, `window_em_converges` | `NonparametricWindowEM.lean` | |
| Theorem 18 | There is always a best mean function, and no lower peak; with no events 0 is a best one. | Panel counts, both likelihoods | `exists_panelBest`, `panel_no_lower_peak`, `zero_panelBest`; that it is 0 until every last inspection: `no_events_zero` | `PanelCounts.lean`, `NonparametricPanelOnly.lean` | |
| Theorem 19 | From any fit, a ceiling for every mean function. | The same | `panel_ceiling`, `panel_best_of_gain` | `PanelCounts.lean` | |
| Theorem 20 | Two best mean functions are the same at both ends of the run of each count that is not 0, and at each unit's last inspection; for the pseudo-likelihood at every inspection. | Units with their inspections and weights | `mle_best_only`, `pseudo_best_only` | `NonparametricPanelOnly.lean` | |
| Theorem 21 | For the pseudo-likelihood the isotonic regression of the mean counts is a best mean function. | The same | `isotonic_panelBest` | `PanelCounts.lean` | That pooling gives the isotonic regression, in finitely many steps |
| Theorem 27 | A piece that costs nothing leaves no best answer. | Any supports in any windows | `no_windowBest_of_free` | `Windows.lean` | |
| Theorem 28 (i) | The condition of Theorem 9 holds exactly if there is no stable run. | Runs | `closed_iff_no_stable` | `WindowBlocks.lean` | |
| Theorem 28 (ii) | There is a best answer exactly if each block has one; with two blocks or more there is another. | Any supports in any windows | `windowBest_iff_blocks`, `not_unique_of_blocks` | `WindowBlocks.lean` | |
| Theorem 32 (i) | After the page's steps, under its condition, there is more than one best answer if the pieces left come in two groups, no window of a row left holding pieces of both. | Any supports in any windows, on finitely many pieces, that have a best answer | `others_of_groups` | `NonparametricOthers.lean` | |
| Theorem 32 (ii) | And there is more than one if some free piece has another in its class. | The same | `others_of_class` | `NonparametricOthers.lean` | |
| Theorem 33 | Of the cumulative hazards that rise at the failure ages alone, Nelson and Aalen's is the only one that expects, up to every failure age, as many failures as were seen. | Failures at known ages and units still running, late entry | `nelson_aalen_balance` | `NelsonAalen.lean` | |
| Theorem 34 | It makes the Poisson form of the likelihood highest; any other hazard that is as high has the same steps at the failure ages. | The same; beside any measure on the ages, also one that is not finite | `nelson_aalen_poisson_any`; for finite ones `nelson_aalen_poisson`, `poisson_shares` | `NonparametricAnyHazard.lean`, `NelsonAalen.lean` | |
| Theorem 35 | Kaplan-Meier's curve is nowhere above Fleming-Harrington's, nor that above Nelson-Aalen's; without ties the last two are the same; and how far apart the first and the last can be. | The same | `km_le_fh`, `fh_le_na`, `fh_eq_na`, `na_sub_km_le` | `NelsonAalen.lean` | |
| Theorem 36 | Nelson and Aalen's steps for tied failures pulled apart add to Fleming and Harrington's step. | The same | `fleming_harrington_pulled_apart` | `NelsonAalen.lean` | |
| Theorem 37 (a) | Where failures happen at set times, Nelson and Aalen's sum is on average the sum of the chances to fail, each times the chance that somebody is at risk. | The number that fail binomial, given how many are at risk | `nelson_aalen_mean`, `nelson_aalen_mean_sum` | `HazardAverages.lean` | |
| Theorem 37 (b) | Where ties come from rounding, Fleming and Harrington's is on average the cumulative hazard, less the integral of the chance that nobody is left; and Nelson and Aalen's step is too low. | The same | `fleming_harrington_mean`, `fleming_harrington_mean_less`, `fleming_harrington_mean_sum`, `rounded_nelson_aalen_low` | `HazardAverages.lean` | |
| Theorem 38 | With the chance 1 Nelson and Aalen's estimate at the `i`-th failure is the mean of the cumulative hazard there, and both are `1 / n + 1 / (n - 1) + ...`, with `i` terms. | Independent lives with one continuous distribution, all followed to their failure | `nelson_aalen_followed` | `NonparametricFollowed.lean` | |
| Theorem 39 | Fleming and Harrington's step is the only one that is `1 / r` for one failure and stays the same in all if one of the tied failures is put just before the others. | Whole numbers at risk | `fh_step_only` | `FlemingHarrington.lean` | Numbers at risk that are not whole |
| Theorem 40 | With `n` units that enter at `m` ages the curve is at least `exp(-m (1 + 1/2 + ... + 1/n))`, so at least `1 / (e n)^m`; and at least `exp(-D)`. | Units of weight 1 | `fh_above_zero`, `fh_above_zero_plain`, `fh_above_failures` | `FlemingHarrington.lean` | |
| Theorem 41 | With more and more units Kaplan-Meier's and Fleming-Harrington's reliability go to the true one, and Nelson-Aalen's to a larger one. | The number that fail binomial, given how many are at risk | `reliability_limits`, `nelson_aalen_limit_larger` | `FlemingHarrington.lean` | |
| Theorem 42 (a) | Over the whole curve Kaplan and Meier's mean squared error is `1 / (6 n)`, and Fleming and Harrington's is less by more than `0.82 / (6 n (2 n + 1))`. With `k` units left the estimates are `k / n` and `exp(H_k - H_n)`. | The same, any number of units | `fleming_harrington_error`; `kaplan_meier_left`, `fleming_harrington_left` | `NonparametricError.lean` | |
| Theorem 42 (b) | At an age with the reliability `s`, `n^2` times the difference of the two goes to `(1 - s) (1 - 5 s) / 4`. | The same, `0 < s < 1` | `error_difference_limit` | `NonparametricError.lean` | |
| Theorem 42 (c) | Of all estimates that depend on `k` alone `(k + 1) / (n + 2)` has the smallest error over the whole curve, `1 / (6 (n + 2))`, and it is the only one. | The same | `best_by_number_left` | `NonparametricError.lean` | |

## How the statements are put

- The pieces are a finite set `κ`, in an order where the page needs one; the row `i` has the support `S i` in the window `W i`,
  sets of pieces, and the count or weight `n i > 0`. `pieceLik` (`Windows.lean`) is the likelihood of masses, a product and not a
  sum of logs, and does not change with a common factor. `PieceBest` is a best answer among all masses that give every window some.
  From masses on pieces to any distribution on the ages is `WindowBest.pieces` and `PieceBest.measure` there.
- `pieceSlope` is the page's `D_k`. A *top* is a point near which nothing is higher, among masses with the sum 1; every peak is one,
  so "every top is a best answer" says more than "every peak".
- Theorem 12: `Step` is one step (a) or (b), `Steps` any number of them, from all rows on all pieces. In (a) any of the pieces inside
  no support that is left may go, not only all of them.
- Theorem 32: `ClassStep` is a step of Theorem 12 with the classes; `Reaches` is the page's condition on the old supports.
  `MoreThanOne` is two best answers with the sum 1 that differ in the mass of some piece.
- Theorem 8: `Moves` has, for each state and time, the distribution of the next move, its time and the state it leads to. `Process` says
  that this does not depend on what was before: from `s`, a move after `t` has the chance to stay until `t` times its chance from
  `t`. `stayAJ` and `moveAJ` are the products of `1 - d / r` and the chance `d_gh / r_g` of a move, from which the matrix of transition
  probabilities is made up. The likelihood of the spells needs no more of a process than its next moves.
- Theorems 14 and 17 are for windows that run to the last piece; for windows that all start at the first piece the order of the
  pieces is taken the other way round, and Theorem 17 says both.
- Theorems 15 and 17 ask that every piece is in some support: so the page has them.
- In Theorem 15 the row `c k` whose window holds `k` and `k + 1` is any; the package takes the one with the largest `m_k`.

- Theorem 20: `Panel` is a set of units, each with its own times of inspection from 0 on, the events between them, and a weight;
  `mleRows` and `pseudoRows` are the rows of the two likelihoods. `panel_best_only` is the same for any rows of which no more weight
  starts than ends at each time after 0.
- Theorems 38 and 42: `Lives` says that the lives are independent, each with the distribution `μ`, which gives no age a chance of its
  own. `rel μ` is the reliability, `hazard μ` minus its log. Failures are counted from 0: `ith x i` is the page's `X_(i+1)`. The
  estimates are those of the rows of the units (`stepHazard`, `kaplanMeier`, `flemingHarrington`), one failure at each age. In (b)
  each number of units may have lives of its own.
- What the page says after the theorems is not in Lean: that the ceilings of blocks of both kinds are added (Theorem 28 (ii) with
  Theorem 14 for each block), and that the package's EM starts on the innermost pieces only with late entry, exact failures and
  running units alone.
- The ceiling of Theorem 15 is stated for rivals with a likelihood above 0: the others have a log-likelihood of minus infinity.

## Tried against the package

The definitions written out in Python beside `_npmle_proof.py`, on 3470 random sets of 2 to 7 rows on 2 to 6 pieces: the log of
`pieceLik` is `log_likelihood` to 2e-14; `sum n g(y)`, with the odds of any masses made smaller as `one_sided_scaled` has it, is
`_one_sided_ceiling` to 6e-13, and nowhere below the likelihood; the sum of `exact_ceiling` is `_exact_shortfall`, but for the
small amount that the package adds for rounding, in 93 cases near a fit. `windowStep` never made the likelihood fall.

## What was found wrong on the page

Nothing.
