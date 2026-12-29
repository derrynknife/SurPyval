# `solved_many_peaks.rst` in Lean

Read: READY at 9ee6f1dd0

`highest rows b` is the page's `ℓ*(b)`: the least upper bound over all scales of `logLik` (`Definitions.lean`) at the shape `b`, the
limit as the rate goes to 0 included. `Apart` is (D). The rate is `k = b * alpha ^ (-b)`, the factor of the hazard on the
log age, as in the proof of Lemma 2.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| (D) | Where there is a best answer (D) holds, so it asks for nothing of such a likelihood. | Rows of every kind in every window that say something; a Weibull, a Gumbel, a GumbelLEV | `weibull_best_apart`, `best_apart`, `explained_or_apart` | `SolvedManyPeaksExplained.lean` | |
| Lemma 1 | On a closed stretch of shapes the highest value at each shape stays within `C h ^ 2 / 2` of its tangent, and so each piece has a ceiling that is too high by `C h ^ 2` at most. | Rows of every kind in every window, with (D), any weights | `highest_near_tangent`, `ceiling_second_order`, `rate_between`; for the Gumbel and the GumbelLEV `line_near_tangent` | `SolvedManyPeaksCeiling.lean`, on `SolvedManyPeaksBend.lean`, `SolvedManyPeaksRows.lean`, `SolvedManyPeaksBest.lean`; `SolvedManyPeaksGumbel.lean` | |
| Lemma 2 | With an exact failure in a window without an end, Lemma 1 holds with the page's `h₀` and `C`. | As Lemma 1, the logs of the finite ages at most 1/2 in size (`Scaled`) | `numbers_near_tangent`; `ceiling_at` makes the ceiling of it | `SolvedManyPeaksNumbers.lean`, `SolvedManyPeaksCeiling.lean` | |
| Lemma 3 (a) | The value at a rate of 0 is a limit of the likelihood, and so not above the best limit. | As Lemma 1 without (D), `N_O = 0`; the best limit with (D) | `limit_at_zero`, `limit_formula`, `limit_not_above`; that `B^∞` of the page on windows (`weibLimit`) is above it: `weib_limit_facts` | `SolvedManyPeaksZero.lean`, `SolvedManyPeaksWindows.lean` | |
| Lemma 3 (b) | With the slope there at most `g`, the highest value is above it by at most `g ^ 2 / (2 μ)`, and not at all if `g ≤ 0`. | the same | `rate_zero_ceiling`; the slope: `slope_at_zero` | the same | |
| Lemma 4 (a) | Each row known to have failed adds at least the page's number to minus the second slope in the rate, and none less than 0; their sum serves as `μ`. | Any legal rows, any weights | `row_bend_eq`, `row_bend_least`, `better_rate_adds` | `SolvedManyPeaksRate.lean` | |
| Lemma 4 (b) | With the slopes at some rates known, no rate adds more than a sum of steps. | the same | `steps_gain` (any concave function), `rows_steps_gain`; both ways of Lemma 4 together: `Adds`, `adds_above` | the same | |
| "The ceilings of the package" (after Lemma 4) | The ceilings that the package works out for a piece are above the curve, and tend to no more than Theorem 1 allows. | As Lemma 1 | `pieceCeiling_above`, `pieceCeiling_serves`; with `B^∞` of the page on windows and nothing assumed `weib_package_serves` | `SolvedManyPeaksPieces.lean`, `SolvedManyPeaksWindows.lean` | the rounding, and which line and which steps the program takes: see "The ceilings" below |
| Lemma 5 | There is a number not below the curve on all shapes up to a lower end, and one on all from an upper end on, and in the limit they are not above the curve's own upper limits there. | As Lemma 1 | `lower_above`, `lower_tends`, `upper_above`, `upper_tends` | `SolvedManyPeaksStart.lean`, `SolvedManyPeaksFar.lean` | see "The ceilings" below |
| Theorem 1 | The method stops for every `ε > 0`, and `H` is then within `ε` of the least upper bound and not above it; so it does wherever there is a best answer. | Any curve, with what its ceilings have to do as a hypothesis (`Ceilings`); then the rows of Lemma 1, for any ceilings of the pieces with the page's property (`PieceCeiling`), which those of Lemma 1 and those of the package have. `B^∞` is the best limit of the page on windows (Theorem 2 there, `limitTop`) | `weibull_solved`; its parts `weibull_ends`, `weibull_right` for any number between the limits at a rate of 0 and `L`; `weibull_bounded`, `second_order_serves`, `weib_limit_facts`; `weibull_best_found`; for any curve `method_ends`, `method_right`, `curve_bounded`; `line_right_and_ends` for the Gumbel and the GumbelLEV (its `E₀`, `E₁` are those of `line_ceilings`: Lemma 5's with the constant added) | `SolvedManyPeaksWindows.lean`, `SolvedManyPeaksRight.lean`, `SolvedManyPeaksMethod.lean`, `SolvedManyPeaksExplained.lean`, `SolvedManyPeaksGumbel.lean` | |
| Theorem 2 (a) | How many looks it takes at most. | As Lemma 1 | `halved_looks` (any curve), `weibull_looks` | `SolvedManyPeaksLooks.lean`, `SolvedManyPeaksWeibull.lean` | |
| Theorem 2 (b) | With a bend at each top they grow with the log of `1 / ε`. | As Lemma 1 | `halved_looks_peaks` (any curve), `weibull_looks_peaks` | the same | |
| Theorem 2 (c) | No number of looks holds for all data. | Units looked at once, some of them in windows with two ends, whole counts | `no_number_of_looks`, on `level_tops`, `one_top`, `looks_at_least` | `SolvedManyPeaksLevel.lean`, `SolvedManyPeaksMany.lean` | |
| Theorem 3 (a) | What is left closes in on the best shapes; if `L` is above the limits at both ends, the ends come to stand where their ceilings are below `H`. | As Lemma 1 | `best_shape_left`, `left_near_best`, `left_near_one_best`, `weibull_left_near_best`; `ends_there` and, all put together, `left_closes_in` | `SolvedManyPeaksLooks.lean`, `SolvedManyPeaksWeibull.lean`, `SolvedManyPeaksMoved.lean` | with ceilings other than those of Lemma 1, see below |
| Theorem 3 (b) | Where the best shapes stand alone, the pieces left lie in short stretches about them with one peak each; the slope says how far off a shape is and how much lower; Newton's steps that are kept in arrive. | As Lemma 1, a best rate above 0 and a second slope below 0 at each best shape | `weibull_tops` (with `Alone`), `off_by_slope`, `weibull_newton`, `newton_arrives` | `SolvedManyPeaksTops.lean`, `SolvedManyPeaksNewton.lean` | |
| Theorem 3 (c) | The ranges of two peaks of one height always have a point in common. | any | `same_height` | `SolvedManyPeaksNewton.lean` | |
| Theorem 4 (a) | All that is known of a dropped piece is that every value on it is below `H`. | As Lemma 1 | `dropped_below`; that it can hold any number of peaks: `many_peaks` (`ManyPeaks.lean`) | `SolvedManyPeaksAll.lean` | |
| Theorem 4 (b) | With ends, and where (2) and (3) hold, every cut into short enough pieces settles each piece, and the falling pieces of the third kind are as many as the peaks. The first kind is shown by one of the two tests of the counting page's Theorem 18 (d) (`Tested`). | As Lemma 1, with the hypotheses of the counting page's Theorems 16 and 17 | `all_peaks`, on `settled_in_the_end`, `settled_near`, `ranges_shrink`, `second_near`, `third_near`, `first_near`, `tested_first` | `SolvedManyPeaksAll.lean`, `SolvedManyPeaksSettled.lean`, `SolvedManyPeaksRanges.lean` | the second and the third kind are shown for ranges near enough to the true ones, and the tests of the first for the true slopes; that outward rounding is near enough is not said |
| Theorem 4 (c) | Where (2) or (3) fails no stretch about the shape is ever settled; and it does not begin for the data named. | As Lemma 1 | `never_settled`, `never_settled_at_zero`, `no_end_if_explained`, `small_end_iff` (`SmallShapes.lean`) | `SolvedManyPeaksSettled.lean`, `SolvedManyPeaksAll.lean`, `SmallShapes.lean` | |

## The Gumbel and the GumbelLEV

`gumbel_same` and `lev_same` (`SolvedManyPeaksGumbel.lean`): for rows on the line with (D) there are rows of ages with (D) of which the Weibull's log-likelihood is the same but for a constant, with
`alpha = e ^ mu`, `beta = 1 / sigma` (`e ^ (- mu)` for the GumbelLEV, whose rows are turned round, with starts and ends exchanged). So `ℓ*` is the same curve but for the constant (`Same.curve`), and
the values and the peaks are the same (`Same.values`, `Same.peaks`, `Same.peaks_card`). Every row of the table holds for the two by that; Lemma 1 and Theorem 1 are written out for them. Their
likelihoods are SurPyval's own (`TruncatedPackage.lean`).

No definition of a likelihood is new here: all of it is `logLik` of `Definitions.lean`, and `Row.valueAt` of `CeilingRows.lean`, which is
shown there to be the same.

## The ceilings

`lowerCeiling`, `upperCeiling` and `pieceCeiling` are the least numbers that Theorem 11 of the counting page, and Theorem 10a with Lemmas 3 and 4, show, over all choices that these leave open: the rate that is held, or the line; the rows of the two closed bounds; the time `tau`;
and what a better rate adds, by either part of Lemma 4 (`Adds`): `s ^ 2 / (2 μ)` with any `f` and any bounds of the hazards, the way down to the rate 0 where the slope is not above 0, or steps to larger rates, as many and as long as one likes. At the lower end rows that say no
more than that a unit watched from the start was found failed may be left out, as they add at most 0 (`others`). The package tries some of these choices (`_better`, `_better_far_on`, `_ceiling_to`, `ceiling_from`) and takes the least it finds. Each is a number above the curve by
the same theorems, so what the package says when it stops is right; that it stops is proven for the least one. An infinite ceiling is one where the theorems show none (`asReal`).

## Found on the way

- Lemma 2 does not need the number 0.42 for `γ`, which rests on a computation: the plain `γ < 1` is enough for the numbers of the lemma.

- Lemma 1 needs no `h₀`: it holds for pieces as long as the stretch. So the `2 D / h₀` of Theorem 2 falls away with the ceilings of Lemma 1.
- Theorem 3 (a) is for the ceilings of Lemma 1, and the page now says so. With the package's own, where Lemma 3 gives the ceiling at a
  rate of 0, it needs the highest value to be above the best limit `B^∞`: that ceiling is never below `B^∞`, and a piece
  whose ceiling is not below `H` is not dropped.
- "Whether there is a best answer" rests on Theorem 2 of the page on windows, which is `best_iff_limits` in `TruncatedLimitsReached.lean`.
