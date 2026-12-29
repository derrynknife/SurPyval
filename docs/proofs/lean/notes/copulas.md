# copulas.rst in Lean

Read: READY at 719003ea6

*Seen*, *range*, *ruled out*, *room* and *power* are the page's words. A row can have any number of series unless two are named.
`theta` is over the whole range of the page, independence included. What is left out is said for each row.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The log density of the series seen is at most the page's bound for each family, and each bound is concave in `theta`. | Any number of series seen | `clayton_density`, `gumbel_density`, `joe_density`, `frank_density`, `clayton_right_concave`, `gumbel_right_concave`, `joe_right_concave`, `frank_right_concave` | `CopulasBounds.lean` | |
| Lemma 2 | As `theta` grows, the likelihood of a row over the page's power of `theta` and its number tends to 1, with `0 < chi <= 1` and `omega > 0`. | A row whose ranges hold the one probability seen, or that is seen in none and whose ranges share one probability only | `lemma2_seen`, `lemma2_none`, `clayton_runs`, `gumbel_runs`, `joe_runs`, `frank_runs` | `CopulasLemma2.lean`, `CopulasClayton.lean`, `CopulasFrank.lean` | |
| Lemma 3 | A row that is ruled out has a likelihood of at most `C (1 + theta)^D e^(-d theta)` with `d > 0`; any other of at most `C (1 + theta)^(D - 1)`. | Any row, from independence on | `lemma3_out`, `lemma3_other`, `out_bound` | `CopulasLemma3.lean`, `CopulasExist.lean` | |
| Lemma 4 | The formula of the log density, and what each kind of row of the Gaussian of two series tends to as `rho` goes to 1. | Any row | `gauss_formula`, `tied_limit`, `apart_small`, `cond_end`, `cond_far_above`, `cond_far_below`, `ranges_apart`, `gauss_touch` | `CopulasGauss.lean`, `CopulasGaussTouch.lean` | |
| Theorem 1 (a) | If some row is ruled out the log-likelihood tends to minus infinity. | Any rows, no truncation; Clayton, Gumbel, Joe, Frank of any number of series, Gaussian of two | `ruled_out`, `gauss_end` | `CopulasTheorem1.lean`, `CopulasGaussBest.lean` | |
| Theorem 1 (b) | If none is, it tends to infinity, minus infinity or a number as `S` is above, below or at 0. | The same | `power_up`, `power_down`, `power_none`, `gauss_end`, `zero_limit` | `CopulasTheorem1.lean`, `CopulasGaussBest.lean`, `CopulasLemma3.lean` | `zero_limit`: for `S = 0` the limit is the sum of the logs of the rows' own, by the weights; those are in `lemma2_seen`, `lemma2_none` and `ranges_limit`. For the Gaussian this sum is not a theorem. |
| Theorem 1 (c) | Rows seen in one series, inside the ranges, or in none with ranges that all start at 0 or all end at 1, are below their limit at every parameter: there is no best answer. | The same | `below_everywhere`, `Family.none_below`, `gauss_none`, `frank_two_none` | `CopulasTheorem1.lean`, `CopulasBest.lean`, `CopulasWindows.lean`, `CopulasFrankTwo.lean` | |
| Theorem 1 | There is a best answer exactly if some parameter is at least as good as the limit, for two ends as the higher of the two. | The same; the Frank of two series over all `theta`, the Gaussian over `-1 < rho < 1` | `clayton_best_iff`, `gumbel_best_iff`, `joe_best_iff`, `frank_best_iff`, `frank_two_best_iff`, `gauss_best_iff` | `CopulasBest.lean`, `CopulasFrankTwo.lean`, `CopulasGaussBest.lean` | The paragraph on truncation: `windows_up`, `windows_none`, `windows_best`, `gauss_windows_up` in `CopulasWindows.lean` say it for one end, and `gauss_windows_best`, `frank_windows_best` in `CopulasWindowsTwo.lean` for the Gaussian and the Frank with their two ends. |
| The share of a window that a row is | The part of a window that a row says adds a number to the log-likelihood that does not depend on the parameters. | Any row whose range and window have a length above 0 | `share_of_window` | `CopulasWindowsTwo.lean` | |
| Corollary | With every row seen in two series or more there is a best answer exactly if some row is ruled out; for the Frank and the Gaussian of two series, if some row has `u != v` and some row `u + v != 1`. | Rows seen in two series or more | `Family.best_iff_two_seen`, `frank_two_best_iff_seen`, `gauss_best_iff_seen` | `CopulasBest.lean`, `CopulasFrankTwo.lean`, `CopulasGaussBest.lean` | The list of the powers for two series has no theorem of its own: it is `power` read off for them. |
| Theorem 2 | The AMH always has a best answer. | Any rows of two series, any truncation | `amh_best` | `CopulasAMH.lean` | |
| Theorem 3 | One number is a ceiling on the peaks of all data with at most `K` rows and `d` series, unless the log-likelihood is the same at every parameter. | Any rows, windows included; Clayton, Gumbel, Joe, Frank of any number of series, Frank, AMH and Gaussian of two; a peak is a point near which nothing in the range is higher | `clayton_count`, `gumbel_count`, `joe_count`, `frank_count`, `frank_two_count`, `amh_count`, `gauss_count` | `GeneralZeroCount.lean`, `GeneralZeroTower.lean`, `GeneralZeroMore.lean`, `CopulasCount.lean`, `CopulasCountFamilies.lean`, `CopulasCountTwo.lean`, `CopulasCountFrank.lean`, `CopulasCountGauss.lean` | (`K` counts the rows and not the different ones: equal rows are one row with the sum of their weights. No theorem from elsewhere is assumed) |
| Theorem 4 (a) | The Gaussian has at most two peaks, and at most two points near which nothing is higher. | Rows seen in both series | `gauss_two_peaks` | `CopulasPeaks.lean` | |
| Theorem 4 (b) | The AMH has at most `(3 K + 2) / 2` of them for `K` different rows, unless the log-likelihood is the same everywhere. | The same | `amh_peaks` | `CopulasAMH.lean` | |
| Theorem 4 (c) | For each family there are data with two answers that are equally good and the best, and a lower value between them. | One row seen in both series | `swap`, `four_c_gauss`, `four_c_frank_two`, `four_c_frank`, `four_c_clayton`, `four_c_joe`, `four_c_gumbel`, `four_c_amh` | `CopulasTwoBest.lean`, `CopulasTwoBestAMH.lean`, `CopulasTwoBestFrank.lean`, `CopulasTwoBestClayton.lean`, `CopulasTwoBestJoe.lean`, `CopulasTwoBestGumbel.lean` | (Series of which nothing is said are not in a row at all, so the same row serves for more series) |
| Convergence is false, after Theorem 4 | For the Clayton, Gumbel, Joe and the Frank with `theta >= 0` there are data with a peak that is not the best. | One row seen in both series | the second half of `four_c_frank`, `four_c_clayton`, `four_c_joe`, `four_c_gumbel` | `CopulasTwoBestFrank.lean`, `CopulasTwoBestClayton.lean`, `CopulasTwoBestJoe.lean`, `CopulasTwoBestGumbel.lean` | No method of climbing is defined. |
| Lemma 5 | A bound on the second derivative over a cell bounds the value and the slope in it; and the slope from two values. | Any function with two derivatives | `copulas_cell`, `copulas_slope` | `CopulasWalk.lean` | |
| Lemma 6 | The second derivative of the log of an integral of positive terms is at most the highest of theirs and a quarter of the square of the range of their slopes. | Terms whose first two derivatives have integrable bounds near the point | `copulas_log_integral` | `CopulasWalk.lean` | |
| Lemma 7 | The chance that all are below, and that all are above, does not fall as the parameter grows. | Clayton, Gumbel, Joe, Frank of any number of series, from independence on; Gaussian and AMH of two | `clayton_rises`, `gumbel_rises`, `joe_rises`, `frank_rises`, `gauss_below`, `gauss_above`, `amh_below`, `amh_above` | `CopulasOrder.lean`, `CopulasOrderFamilies.lean`, `CopulasOrderTwo.lean` | (The Frank of two with `theta < 0` is `like_turned` in `CopulasFrankTwo.lean`) |
| Lemma 8 | The bounds of the page's table on the chance of a range that does not hold what was seen. | One series seen, one range | `clayton_low`, `clayton_high`, `gumbel_low`, `gumbel_high`, `joe_low`, `joe_high`, `frank_low`, `frank_high` | `CopulasGiven.lean` | |
| Theorem 5 | If the walk by cells on both sides of the fit stays at most `M`, and what lies past it does, the log-likelihood is at most `M` everywhere. | Any log-likelihood of one number with two derivatives in the cells | `copulas_ceiling` | `CopulasWalk.lean` | |
| What the code puts into it, after Theorem 5: the numbers `K_j` | A chance of ranges is the integral of the positive terms over a cube; a mass is above the lines from its two ends with the steepest slopes allowed. | Any row; any function with a derivative within two numbers | `cube_eq`, `above_lines` | `CopulasCells.lean` | The formulas of the second derivatives, the interval arithmetic and the rounding, which the page assumes. |
| What the code puts into it, after Theorem 5: past the last point | Each kind of row, and each window, stays within its bound from the last point on. | Seen in two series or more; in one; in none; windows open at the same side, or with one series turned | `dense_far`, `clayton_far`, `gumbel_far`, `joe_far`, `frank_far`, `one_low`, `one_high`, `one_le_one`, `low_side_falls`, `high_side_falls`, `none_le_length`, `none_far`, `window_far`, `window_outside`, `window_side`; for the Gaussian `gauss_far`, `one_far`, `one_far'`, `gauss_le_length`, `gauss_none_far`, `gauss_window_side`, `gauss_window_outside` | `CopulasFar.lean`, `CopulasFarSeen.lean`, `CopulasFarGauss.lean`, `CopulasCells.lean` | Lemma 1's right sides are the page's, and not the slightly other constants of the code for two series. |
| Theorem 6 | With `N > 0` and `W` not singular there is a best answer. | Rows seen in some series and known to ranges in the others; all correlation matrices, or those in any closed set | `six` | `CopulasSix.lean` | |
| Peaks, after Theorem 6 | With `W = s I` and `s < 1/2` two different matrices are equally good and the best. | Every row seen in every series, two series or more | `six_two_best` | `CopulasSixPeaks.lean` | |
| Theorem 7 | With `d < log 2 - 1/2` at the fit every matrix as good is where the log-likelihood is strictly concave, and there is one best answer at most. | Every row seen in every series; any convex set of matrices | `fit_convex`, `seven_bowl`, `seven_one` | `CopulasMatrices.lean` | (That there is one is Theorem 6) |
| After Theorem 7: all correlations equal | `W` may first be averaged over the orders of the series. | Any `W`; a matrix that no order of the series changes | `averaged_fit`, `equal_order` | `CopulasCells.lean` | |
| Lemma 9 | Along `R + t E` the log of the likelihood of a row has two derivatives, and the second is at most `tr M^2 / 2`. | Any row | `nine`, `nine_page`, `nine_full` | `CopulasCensored.lean`, `CopulasNineTwice.lean` | |
| Theorem 8 | The same as Theorem 7 with censored rows, where all eigenvalues of `R^-1 W` are at least `m0 > (1 + C/N) / 2`. | Any rows, no truncation | `logLik_concave`, `eight` | `CopulasCensored.lean` | (The eigenvalues of `R^-1 W` are at least `m0` exactly if `W - m0 R` has none below 0: `eigen_at_least` in `CopulasCells.lean`) |
| How the hypothesis of Theorem 8 is shown | Steps 1 to 3: the ceilings on the rows, what they leave for the eigenvalues, and that the slices together give the hypothesis. | Rows seen in two series or more, in one, in none | `like_le_seen`, `step_one`, `step_one_seen`, `step_one_none`, `step_two`, `step_two_any`, `room_one`, `room_two`, `step_three` | `CopulasMarginal.lean`, `CopulasCeilings.lean` | The numbers are the code's, with its rounding. |
| The ceiling, and convergence, after Theorem 8 | | | | | Both are theorems of the first page (4, 5 and 6 there), put to use here; nothing of its own in Lean. That the points as good as a start are closed and bounded is in the proof of `six`. |
| Theorem 9 (a) | If the tied rows weigh more than those ruled out and those whose ranges share one point only, the Student-t's log-likelihood has no bound: no best answer. The same for the opposite rows. | Rows of two series, seen, below, above or between, any truncation | `student_unbounded`, `student_none`, `student_none_opposite` | `CopulasStudentTied.lean` | |
| Theorem 9 (b) | With more weight on the plain rows than on the tied and than on the opposite there is a highest point over the Student-t and the Gaussian copulas; it is a Student-t copula if one is better than every Gaussian. | Rows of two series, seen, below, above or between, no truncation | `student_best`, `student_or_gauss` | `CopulasStudentPath.lean`, `CopulasStudentRows.lean`, `CopulasStudentTail.lean`, `CopulasStudentEdges.lean`, `CopulasStudentBest.lean`, `CopulasStudentExists.lean` | |
| Theorem 15 | With rows that are below their limits towards `u = v`, or towards `u + v = 1`, no Student-t copula is the best. | Rows seen in one series inside the range of the other, or in none with ranges that all start at 0 or all end at 1 | `student_limit` | `CopulasStudentLimit.lean` | |
| Theorem 10 | A vine whose later pairs are independence has a best answer exactly if each pair of the first tree has, and it is these together; what each pair is short of adds up. | Rows seen in every series | `vine_best`, `vine_best_iff`, `vine_within` | `CopulasSums.lean` | |
| Theorem 11 | With as many different rows of the design as columns, and full rank, there is a best answer exactly if each group has one at a finite number, and ceilings add up. | Any rows | `copulas_groups_best_iff`, `copulas_groups_ceiling` | `CopulasSums.lean` | |
| Theorem 12 | The Frank and the Gaussian with a dependence that follows covariates have a best answer. | Rows of two series; the design of those seen in both with `u != v` and `u + v != 1` of full rank; coefficients in any space of finite dimension | `frank_covariates`, `gauss_covariates` | `CopulasCovariates.lean` | |
| Theorem 13 | The bound on a box of coefficients from the second derivatives of the rows, and the highest value of the quadratic. | Rows with two derivatives at every number; any convex set in the place of a box | `box_ceiling`, `quadratic_ceiling` | `CopulasSums.lean` | |
| Theorem 14 | If the rows seen in both series on any one line weigh less than half of all seen in both, there is a best answer over the four parameters of the margins and that of the copula. | Rows of two series, seen, below, above or between, no truncation. 1: Clayton, Gumbel, Joe, AMH, as they are and with both series turned, any of the four laws. 2: Frank, Gaussian, and the others with one series turned, normal or logistic law | `fourteen_clayton`, `fourteen_gumbel`, `fourteen_joe`, `fourteen_amh`, `fourteen_frank`, `fourteen_gauss`, `fourteen_one_turned`; the laws `normal_tame`, `logistic_tame`, `smallest_tame`, `largest_tame` | `CopulasJointLaws.lean`, `CopulasJointRows.lean`, `CopulasJointMore.lean`, `CopulasJointCore.lean`, `CopulasJointBest.lean`, `CopulasJointEnds.lean`, `CopulasJointTheorem.lean`, `CopulasJointMoving.lean`, `CopulasJointFamilies.lean`, `CopulasJointAMH.lean`, `CopulasJointGauss.lean`, `CopulasJointFourteen.lean` | |
| For the AMH the two laws may be of different kinds | The same with a law for each series; no line is needed, only two different ages in each series among the rows seen in both. | The AMH as it is, with one series turned, or both | `amh_kinds`, `amh_kinds_turned` | `CopulasJointKinds.lean` | |
| The condition cannot simply be dropped, after Theorem 14 | The Clayton with Weibull margins has no best answer for the log ages (0, 0), (1, 1), (2, 2.05). | These three rows | `fourteen_needed`, `needed_rows`, `exponent_above` | `CopulasJointNeeded.lean` | |

## How the definitions are the page's

- `CopulasRows.lean`: a generator is `D k`, which is `(-1)^k` times the `k`-th derivative of `psi`, `tau = psi^-1` and `g = -tau'`.
  `Gen.like` is the likelihood of a row: the product of the `g` of the series seen, times `D k` differenced over the ranges.
  `Gen.Good` asks that these are derivatives of each other, above 0, and that `tau` is the inverse; it is proven for each family
  at every parameter (`clayton_good`, `gumbel_good`, `joe_good`, `frank_good`, `indep_good`).
- `CopulasGauss.lean`: the rows are in normal scores, and a range is between two numbers of `EReal`. The chance of two ranges is the
  integral over the first of the chance of the second given it; `ranges_symm` says that the series can change places.
- `CopulasFrankTwo.lean`: the usual formulas for `theta` of either sign. `like_right` says that for `theta >= 0` they are those of
  `CopulasRows.lean`, and `like_turned` that `-theta` is `theta` with one series turned.
- `Runs` in `CopulasPowers.lean` is all that Theorem 1 needs of a family. The proof is not the page's: the bounds on the densities
  (Lemma 1) are not used in it. `D k t <= ((k + 1) / t)^k`, for any generator, takes their place.

- `CopulasStudentRows.lean`: the Student-t with `nu = 1 / p^2` and, at `p = 0`, the Gaussian. `row_student` and `row_gauss` say that it is
  the likelihood of `CopulasStudent.lean` and that of `CopulasGauss.lean`.
- `CopulasCensored.lean`: a row says which series are seen and gives a range between two numbers of `EReal` for each of the others; its
  likelihood is the normal density integrated over the ranges, over the densities of the scores seen.

- `CopulasJointFourteen.lean`: a margin is a location, a scale and one of the four laws, on the scale of the logs of the ages where the
  law is that of a log. `put` takes what a row says to that scale, `toSide` to chances, `toScore` to normal scores; `ownLog` is the log
  density of the margin of a series that is seen. The density is that of the log age, which adds a number to the log-likelihood that does
  not depend on the parameters. `OffLines` is the condition `N > 2 m`.
- `GeneralZeroTower.lean`: `Built` says that a family of functions of the parameter, one for each set of data, is made from numbers that
  depend on the data alone by sums, products, quotients, exponentials, logs and antiderivatives.

## Where the proof is not the page's

- Theorem 3: the page uses a theorem of Khovanskii. In Lean none is assumed: a sum of powers of an exponential, or of an antiderivative,
  has at most a number of zeros more than its slope over one of its coefficients (Rolle), and that has one power less. All the functions
  on the page's list are of these two kinds. The Frank of two series is counted on the whole line at once.
- Theorem 4 (c): the Clayton's row is `(1/U, 1/2.86)` with `U` up to 2.5, the Gumbel's `x = 0.7569` with `y` from 0.1 to 0.3025, and the
  Frank's `u` ends at 0.45: numbers that are easier to compute with. The argument is the page's.

- Lemma 7: the slope in the parameter is a sum of products of differences of `-psi'` and of the slope of `tau`, all of one sign. No
  mixture and no theorem of Bernstein. The Gaussian: the difference at two values of `rho` changes its sign once and has the mean 0.
- Theorem 7: `R` and `W` are made diagonal together, and each entry is a function of one number.
- Lemma 9: `log P + (log det R) / 2` is concave, by a theorem of Prekopa, which is proven in `GeneralLeindler.lean`. The inequality of
  Brascamp and Lieb is not used.
- Theorem 9 (b): the chances above two scores are compared, in the place of the chance above one to the first order.
- Theorem 6: `log P` is at most a constant less half of `log det R` for every row, in the place of Fischer's inequality.

## Tried against the package

The definitions in Python beside `_rows_loglik` of the package, on random rows seen, below, above and between: Clayton, Gumbel, Joe
and Frank of two, three and four series, 720 rows, the logs within 1.4e-6 (the plain alternating sum loses digits); the Gaussian of
two, 150 rows, within 1e-8 (its integral by quadrature); the AMH and the Frank of two with `theta` of either sign, 150 rows each,
within 2e-13; the Student-t of two, 150 rows, within 2e-9 (by quadrature);
the Gaussian of three and four series with up to three known to ranges, 173 rows, within 2e-13; margins and copula together, Clayton
and AMH with each pair of the four laws, 255 sets of six rows, within 1e-7 of its size (sets with a chance within 1e-5 of 0 or 1 left out, where the package
cuts them off). The steps of `Walk` in `CopulasWalk.lean` are those of `_climb` in `_proof.py`.

## Found wrong on the page

No statement. Lemma 6 needs that the integral can be differentiated twice under the sign, which the page took for granted; the clause is on
the page now.

## Of use to another page

`GeneralZeroTower.lean` (`Built.few`, `Built.peaks`: one ceiling on the zeros, and on the peaks, of all functions of one kind; for any page that
counts them), `CopulasTwoEnds.lean` (`two_ends`: a best answer over a range with two open ends, from the limits there), `chain_limit` in
`CopulasLimits.lean` (functions whose derivatives alternate in sign converge with all derivatives), `tops_le` in
`CopulasPeaks.lean` (how many tops the degree of a polynomial allows).
