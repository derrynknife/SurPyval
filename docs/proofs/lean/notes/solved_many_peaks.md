# `solved_many_peaks.rst` in Lean

Work in progress: a row without a theorem is still to be done.

`highest rows b` is the page's `ℓ*(b)`: the least upper bound over all scales of `logLik` (`Definitions.lean`) at the shape `b`, the
limit as the rate goes to 0 included. `Apart` is (D). The rate is `k = b * alpha ^ (-b)`, the factor of the hazard on the
log age, as in the proof of Lemma 2.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | On a closed stretch of shapes the highest value at each shape stays within `C h ^ 2 / 2` of its tangent, and so each piece has a ceiling that is too high by `C h ^ 2` at most. | Rows of every kind in every window, with (D), any weights; a Weibull | `highest_near_tangent`, `ceiling_second_order`, `rate_between` | `SolvedManyPeaksCeiling.lean`, on `SolvedManyPeaksBend.lean`, `SolvedManyPeaksRows.lean`, `SolvedManyPeaksBest.lean` | Gumbel and GumbelLEV |
| Lemma 2 | The numbers `h₀` and `C`. | | | | all |
| Lemma 3 | The ceiling at a rate of 0. | | | | all |
| Lemma 4 | What a better rate adds, row by row. | | | | all |
| Lemma 5 | The ceilings beyond the two ends. | | | | all |
| Theorem 1 | The method stops for every `ε > 0`, and `H` is then within `ε` of the least upper bound and not above it. | Any curve, with what its ceilings have to do as a hypothesis (`Ceilings`) | `method_ends`, `method_right`, `curve_bounded` | `SolvedManyPeaksMethod.lean` | that the ceilings of the rows have those properties (Lemma 5) |
| Theorem 2 (a) | How many looks it takes at most. | As Lemma 1 | `halved_looks` (any curve), `weibull_looks` | `SolvedManyPeaksLooks.lean`, `SolvedManyPeaksWeibull.lean` | Gumbel and GumbelLEV |
| Theorem 2 (b) | With a bend at each top they grow with the log of `1 / ε`. | As Lemma 1 | `halved_looks_peaks` (any curve), `weibull_looks_peaks` | the same | Gumbel and GumbelLEV |
| Theorem 2 (c) | No number of looks holds for all data. | | | | all |
| Theorem 3 (a) | What is left closes in on the best shapes. | As Lemma 1 | `best_shape_left`, `left_near_best`, `left_near_one_best`, `weibull_left_near_best` | the same | Gumbel and GumbelLEV; with ceilings other than those of Lemma 1, see below |
| Theorem 3 (b), (c) | How far off a shape is, by its slope. | | | | all |
| Theorem 4 | All the peaks. | | | | all |

## Found on the way

- Lemma 1 needs no `h₀`: it holds for pieces as long as the stretch. So the `2 D / h₀` of Theorem 2 falls away with the ceilings of Lemma 1.
- Theorem 3 (a) is for the ceilings of Lemma 1. The page does not say so. With the package's own, where Lemma 3 gives the ceiling at a
  rate of 0, it needs the highest value to be above the best limit `B^∞`: that ceiling is never below `B^∞`, and a piece
  whose ceiling is not below `H` is not dropped.
