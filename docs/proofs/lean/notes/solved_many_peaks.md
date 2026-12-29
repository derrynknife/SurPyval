# `solved_many_peaks.rst` in Lean

Work in progress: a row without a theorem is still to be done.

`highest rows b` is the page's `ℓ*(b)`: the least upper bound over all scales of `logLik` (`Definitions.lean`) at the shape `b`, the
limit as the rate goes to 0 included. `Apart` is (D). The rate is `k = b * alpha ^ (-b)`, the factor of the hazard on the
log age, as in the proof of Lemma 2.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | On a closed stretch of shapes the highest value at each shape stays within `C h ^ 2 / 2` of its tangent, and so each piece has a ceiling that is too high by `C h ^ 2` at most. | Rows of every kind in every window, with (D), any weights; a Weibull | `highest_near_tangent`, `ceiling_second_order`, `rate_between` | `SolvedManyPeaksCeiling.lean`, on `SolvedManyPeaksBend.lean`, `SolvedManyPeaksRows.lean`, `SolvedManyPeaksBest.lean` | Gumbel and GumbelLEV |
| Lemma 2 | With an exact failure in a window without an end, Lemma 1 holds with the page's `h₀` and `C`. | As Lemma 1, the logs of the finite ages at most 1/2 in size (`Scaled`) | `numbers_near_tangent`; `ceiling_at` makes the ceiling of it | `SolvedManyPeaksNumbers.lean` | Gumbel and GumbelLEV |
| Lemma 3 (a) | The value at a rate of 0 is a limit of the likelihood, and so not above the best limit. | As Lemma 1 without (D), `N_O = 0` | `limit_at_zero`, `limit_formula`, `limit_not_above` | `SolvedManyPeaksZero.lean` | that the page on windows has this limit in its `B^∞`: here `V` is any number that no such limit is above |
| Lemma 3 (b) | With the slope there at most `g`, the highest value is above it by at most `g ^ 2 / (2 μ)`, and not at all if `g ≤ 0`. | the same | `rate_zero_ceiling`; the slope: `slope_at_zero` | the same | Gumbel and GumbelLEV |
| Lemma 4 (a) | Each row known to have failed adds at least the page's number to minus the second slope in the rate, and none less than 0; their sum serves as `μ`. | Any legal rows, any weights | `row_bend_eq`, `row_bend_least`, `better_rate_adds` | `SolvedManyPeaksRate.lean` | Gumbel and GumbelLEV |
| Lemma 4 (b) | With the slopes at some rates known, no rate adds more than a sum of steps. | the same | `steps_gain` (any concave function), `rows_steps_gain` | the same | Gumbel and GumbelLEV |
| Lemma 5 | There is a number not below the curve on all shapes up to a lower end, and one on all from an upper end on, and in the limit they are not above the curve's own upper limits there. | As Lemma 1 | `lower_above`, `lower_tends`, `upper_above`, `upper_tends` | `SolvedManyPeaksStart.lean`, `SolvedManyPeaksFar.lean` | Gumbel and GumbelLEV; see "The ceilings beyond the ends" below |
| Theorem 1 | The method stops for every `ε > 0`, and `H` is then within `ε` of the least upper bound and not above it. | Any curve, with what its ceilings have to do as a hypothesis (`Ceilings`); then the rows of Lemma 1, for any ceilings of the pieces with the page's property (`PieceCeiling`), which those of Lemma 1 have | `method_ends`, `method_right`, `curve_bounded`; `weibull_ends`, `weibull_right`, `weibull_bounded`, `second_order_serves` | `SolvedManyPeaksMethod.lean`, `SolvedManyPeaksRight.lean` | Gumbel and GumbelLEV; that (D) holds wherever there is a best answer (the page on windows, Theorem 3) |
| Theorem 2 (a) | How many looks it takes at most. | As Lemma 1 | `halved_looks` (any curve), `weibull_looks` | `SolvedManyPeaksLooks.lean`, `SolvedManyPeaksWeibull.lean` | Gumbel and GumbelLEV |
| Theorem 2 (b) | With a bend at each top they grow with the log of `1 / ε`. | As Lemma 1 | `halved_looks_peaks` (any curve), `weibull_looks_peaks` | the same | Gumbel and GumbelLEV |
| Theorem 2 (c) | No number of looks holds for all data. | | | | all |
| Theorem 3 (a) | What is left closes in on the best shapes. | As Lemma 1 | `best_shape_left`, `left_near_best`, `left_near_one_best`, `weibull_left_near_best` | the same | Gumbel and GumbelLEV; with ceilings other than those of Lemma 1, see below |
| Theorem 3 (b), (c) | How far off a shape is, by its slope. | | | | all |
| Theorem 4 | All the peaks. | | | | all |

No definition of a likelihood is new here: all of it is `logLik` of `Definitions.lean`, and `Row.valueAt` of `CeilingRows.lean`, which is
shown there to be the same.

## The ceilings beyond the ends

`lowerCeiling` and `upperCeiling` are the least numbers that Theorem 11 of the counting page shows, over all choices that it leaves open (the rate that is
held, the second rate, the rows of the two closed bounds, the time `tau`). The package tries some of these choices and takes the least it finds. Each is
a number above the curve by the same theorem, so what the package says when it stops is right; that it stops is proven for the least one.

## Found on the way

- Lemma 2 does not need the number 0.42 for `γ`, which rests on a computation: the plain `γ < 1` is enough for the numbers of the lemma.

- Lemma 1 needs no `h₀`: it holds for pieces as long as the stretch. So the `2 D / h₀` of Theorem 2 falls away with the ceilings of Lemma 1.
- Theorem 3 (a) is for the ceilings of Lemma 1. The page does not say so. With the package's own, where Lemma 3 gives the ceiling at a
  rate of 0, it needs the highest value to be above the best limit `B^∞`: that ceiling is never below `B^∞`, and a piece
  whose ceiling is not below `H` is not dropped.
