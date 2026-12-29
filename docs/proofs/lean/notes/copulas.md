# copulas.rst in Lean

*Seen*, *range*, *ruled out*, *room* and *power* are the page's words. A row can have any number of series unless two are named.
`theta` is over the whole range of the page, independence included. What is left out is said for each row.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The log density of the series seen is at most the page's bound for each family, and each bound is concave in `theta`. | Any number of series seen | `clayton_density`, `gumbel_density`, `joe_density`, `frank_density`, `clayton_right_concave`, `gumbel_right_concave`, `joe_right_concave`, `frank_right_concave` | `CopulasBounds.lean` | |
| Lemma 2 | As `theta` grows, the likelihood of a row over the page's power of `theta` and its number tends to 1, with `0 < chi <= 1` and `omega > 0`. | A row whose ranges hold the one probability seen, or that is seen in none and whose ranges share one probability only | `lemma2_seen`, `lemma2_none`, `clayton_runs`, `gumbel_runs`, `joe_runs`, `frank_runs` | `CopulasLemma2.lean`, `CopulasClayton.lean`, `CopulasFrank.lean` | |
| Lemma 3 | A row that is ruled out has a likelihood of at most `C theta^N e^(-d theta)` with `d > 0`. | Any row | `out_bound` | `CopulasExist.lean` | The bound holds from some `theta` on, and not from independence on; the power `N` is the number of series seen and not that of the page. The second sentence follows from Lemma 2 from some `theta` on and has no theorem of its own. |
| Lemma 4 | The formula of the log density, and what each kind of row of the Gaussian of two series tends to as `rho` goes to 1. | Any row | `gauss_formula`, `tied_limit`, `apart_small`, `cond_end`, `cond_far_above`, `cond_far_below`, `ranges_apart`, `gauss_touch` | `CopulasGauss.lean`, `CopulasGaussTouch.lean` | |
| Theorem 1 (a) | If some row is ruled out the log-likelihood tends to minus infinity. | Any rows, no truncation; Clayton, Gumbel, Joe, Frank of any number of series, Gaussian of two | `ruled_out`, `gauss_end` | `CopulasTheorem1.lean`, `CopulasGaussBest.lean` | |
| Theorem 1 (b) | If none is, it tends to infinity, minus infinity or a number as `S` is above, below or at 0. | The same | `power_up`, `power_down`, `power_none`, `gauss_end` | `CopulasTheorem1.lean`, `CopulasGaussBest.lean` | |
| Theorem 1 (c) | Rows seen in one series, inside the ranges, or in none with ranges that all start at 0 or all end at 1, are below their limit at every parameter: there is no best answer. | The same | `below_everywhere`, `Family.none_below`, `gauss_none`, `frank_two_none` | `CopulasTheorem1.lean`, `CopulasBest.lean`, `CopulasWindows.lean`, `CopulasFrankTwo.lean` | |
| Theorem 1 | There is a best answer exactly if some parameter is at least as good as the limit, for two ends as the higher of the two. | The same; the Frank of two series over all `theta`, the Gaussian over `-1 < rho < 1` | `clayton_best_iff`, `gumbel_best_iff`, `joe_best_iff`, `frank_best_iff`, `frank_two_best_iff`, `gauss_best_iff` | `CopulasBest.lean`, `CopulasFrankTwo.lean`, `CopulasGaussBest.lean` | The paragraph on truncation: `windows_up`, `windows_none`, `windows_best`, `gauss_windows_up` in `CopulasWindows.lean` say it for one end, but for the second sentence on the Gaussian and on the Frank's end below 0. |
| Corollary | With every row seen in two series or more there is a best answer exactly if some row is ruled out; for the Frank and the Gaussian of two series, if some row has `u != v` and some row `u + v != 1`. | Rows seen in two series or more | `Family.best_iff_two_seen`, `frank_two_best_iff_seen`, `gauss_best_iff_seen` | `CopulasBest.lean`, `CopulasFrankTwo.lean`, `CopulasGaussBest.lean` | |
| Theorem 2 | The AMH always has a best answer. | Any rows of two series, any truncation | `amh_best` | `CopulasAMH.lean` | |
| Theorem 3 | | | | | Not in Lean yet. |
| Theorem 4 (a) | The Gaussian has at most two peaks, and at most two points near which nothing is higher. | Rows seen in both series | `gauss_two_peaks` | `CopulasPeaks.lean` | |
| Theorem 4 (b) | The AMH has at most `(3 K + 2) / 2` of them for `K` different rows, unless the log-likelihood is the same everywhere. | The same | `amh_peaks` | `CopulasAMH.lean` | |
| Theorem 4 (c) | | | | | Not in Lean yet. |
| Lemma 5 | A bound on the second derivative over a cell bounds the value and the slope in it; and the slope from two values. | Any function with two derivatives | `copulas_cell`, `copulas_slope` | `CopulasWalk.lean` | |
| Lemma 6 | The second derivative of the log of an integral of positive terms is at most the highest of theirs and a quarter of the square of the range of their slopes. | Terms whose first two derivatives have integrable bounds near the point | `copulas_log_integral` | `CopulasWalk.lean` | |
| Lemma 7 | | | | | Not in Lean yet. |
| Lemma 8 | The bounds of the page's table on the chance of a range that does not hold what was seen. | One series seen, one range | `clayton_low`, `clayton_high`, `gumbel_low`, `gumbel_high`, `joe_low`, `joe_high`, `frank_low`, `frank_high` | `CopulasGiven.lean` | |
| Theorem 5 | If the walk by cells on both sides of the fit stays at most `M`, and what lies past it does, the log-likelihood is at most `M` everywhere. | Any log-likelihood of one number with two derivatives in the cells | `copulas_ceiling` | `CopulasWalk.lean` | |
| Theorem 6 | | | | | Not in Lean yet. |
| Theorem 7 | | | | | Not in Lean yet. |
| Lemma 9 | | | | | Not in Lean yet. |
| Theorem 8 | | | | | Not in Lean yet. |
| Theorem 9 (a) | If the tied rows weigh more than those ruled out and those whose ranges share one point only, the Student-t's log-likelihood has no bound: no best answer. The same for the opposite rows. | Rows of two series, seen, below, above or between, any truncation | `student_unbounded`, `student_none`, `student_none_opposite` | `CopulasStudentTied.lean` | |
| Theorem 9 (b) | | | | | Not in Lean yet. |
| Theorem 15 | | | | | Not in Lean yet. |
| Theorem 10 | A vine whose later pairs are independence has a best answer exactly if each pair of the first tree has, and it is these together; what each pair is short of adds up. | Rows seen in every series | `vine_best`, `vine_best_iff`, `vine_within` | `CopulasSums.lean` | |
| Theorem 11 | With as many different rows of the design as columns, and full rank, there is a best answer exactly if each group has one at a finite number, and ceilings add up. | Any rows | `copulas_groups_best_iff`, `copulas_groups_ceiling` | `CopulasSums.lean` | |
| Theorem 12 | | | | | Not in Lean yet. |
| Theorem 13 | The bound on a box of coefficients from the second derivatives of the rows, and the highest value of the quadratic. | Rows with two derivatives at every number; any convex set in the place of a box | `box_ceiling`, `quadratic_ceiling` | `CopulasSums.lean` | |
| Theorem 14 | | | | | Not in Lean yet. |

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

## Tried against the package

The definitions in Python beside `_rows_loglik` of the package, on random rows seen, below, above and between: Clayton, Gumbel, Joe
and Frank of two, three and four series, 720 rows, the logs within 1.4e-6 (the plain alternating sum loses digits); the Gaussian of
two, 150 rows, within 1e-8 (its integral by quadrature); the AMH and the Frank of two with `theta` of either sign, 150 rows each,
within 2e-13; the Student-t of two, 150 rows, within 2e-9 (by quadrature). The steps of `Walk` in `CopulasWalk.lean` are those of `_climb` in `_proof.py`.

## Found wrong on the page

Nothing so far. Lemma 6 needs that the integral can be differentiated twice under the sign, which the page took for granted; the clause is on
the page now.

## Of use to another page

`CopulasTwoEnds.lean` (`two_ends`: a best answer over a range with two open ends, from the limits there), `chain_limit` in
`CopulasLimits.lean` (functions whose derivatives alternate in sign converge with all derivatives), `tops_le` in
`CopulasPeaks.lean` (how many tops the degree of a polynomial allows).
