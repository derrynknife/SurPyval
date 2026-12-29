# other_measures.rst in Lean: spacings and least squares

The note covers Theorems 6 to 18, 25 and 26 and Lemma C. The plots (Theorems 1, 2, 27, 28 and 30) are in `Plotting`, `PlotPivot` and `ThreeAges`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 6 | The log of the product of spacings is the log-likelihood of the made-up rows. | exact failures at one age or more with any ties, units found failed and still running, any law | `spacings_are_rows` | `OtherMeasuresSpacings` | that with no exact failure the measure is the log-likelihood of the censored units alone |
| Theorem 7 (1) | With failures at two ages there is exactly one best answer. | the same, for the seven families | `spacings_two_ages` | `OtherMeasuresSpacings` | |
| Theorem 7 (2) | With two or more failures at one age, there is exactly one if something was seen beside it, and none otherwise. | the same | `spacings_one_age` | `OtherMeasuresSpacings` | |
| Theorem 7 (3) | With one failure, there is exactly one if something was seen beside it and `ū > v̄`, and none otherwise, but for a whole line of them where every unit is at its age. | the same | `spacings_one_failure`, `spacings_one_failure_line` | `OtherMeasuresSpacings` | |
| After Theorem 7 (3) | With one failure and every unit at its age, any family that gives that age every chance has as its best answers the members with the share of the rows found failed; the Gamma, InverseGaussian and BirnbaumSaunders are such. | every unit at the one age; units still running at age 0 say nothing, and the code leaves them out before | `any_chance_best`, `gamma_any_chance`, `inverse_gaussian_any_chance`, `birnbaum_saunders_any_chance` | `OtherMeasuresAnyChance` | |
| Theorem 8 | The Exponential and the Rayleigh have exactly one best rate if and only if some unit failed and some lasted past an age above 0. | any rows without windows | `rate_one_best_iff`, `rate_none`, `rate_only_peak`; every row at age 0 `rate_all_the_same`; for spacings `spacings_rate` | `OtherMeasuresRate` | see below |
| Theorem 9 | The best Uniform reaches `r / (N - 1)` beyond the first and the last age. | `N` failures alone, at two ages or more | `uniform_spacings_best`; the cases of one age `uniform_spacings_none`, `uniform_spacings_line` | `OtherMeasuresUniform` | |
| Theorem 25 | In a window without an end there is exactly one best rate; in one with an end, if the mean of the middles of the made-up rows is below the middle of the window, and none otherwise. | failures inside the window, units found failed and still running in it | `spacings_window_open`, `spacings_window_shut`; for any rows `window_best_iff`; one peak at most `window_only_top` | `OtherMeasuresWindowRows`, `OtherMeasuresWindow` | |
| Theorem 10 | With failures at two ages an Exponential or a Rayleigh with an offset has exactly one best answer, and no other top. | any ties, units found failed and still running; the offset before the first age `t₀` by which some unit is known to have failed | `offset_one_best`; the fit at a kink `kink`; the laws `laws_moved` | `OtherMeasuresOffsetRate` | that a climb reaches it, which the page has from the likelihood page |
| Theorem 11 | If two or more units failed at the first age and none was found failed before it, the measure has no upper limit. | the same, for the Weibull, LogNormal and LogLogistic with an offset | `offset_no_limit` | `OtherMeasuresOffsetNone` | |
| Theorem 12 | Otherwise, with three different ages, there is a best answer if and only if some member is no worse than the best limit law. | the same | `offset_best_iff`; the slope that is enough `offset_best_of_slope`; the bounds `in_a_box` | `OtherMeasuresOffsetBest`, `OtherMeasuresOffsetShape`, `OtherMeasuresOffsetCurve` | the example of a measure that falls and rises again, which is a computation |
| Theorem 13 | On a piece of offsets there is a concave function above the measure, equal to it at the start of the piece. | the same | `ceil_concave`, `ceil_above`, `ceil_at_start`; the last piece `last_piece`; what is added to it `pushes` | `OtherMeasuresOffsetPiece`, `OtherMeasuresOffsetChord` | that a run of the code covers all offsets, and the rounding |
| Theorem 14 | If its slope at the best limit law is below 0, every member of the first piece is below that law; and with the others below too there is no best answer. | the same | `slope_holds`, `first_piece_below`; with Theorem 12 `no_best_with_offset` | `OtherMeasuresOffsetSlope`, `OtherMeasuresOffsetTriangle` | |
| Theorem 15 | Three slopes near by hold the best limit law in a triangle, and with it the slope of Theorem 14 is bounded. | the same | `best_ahead`, `highest_at_corner`, `slope_bounded` | `OtherMeasuresOffsetTriangle` | the rounding, which the page says is an estimate |
| Before Theorem 16 | Points at one age count as one at their mean, and points at the age 0 of a life add a constant. | any weights | `points_at_one_age`, `points_without_chance` | `OtherMeasuresSquaresPoints` | |
| Lemma C | There is a best least-squares answer if and only if some member is no worse than every flat law and every step. | points at different ages, with any weights | `squares_best_iff` | `OtherMeasuresSquares` | |
| Theorem 16 | The four cases of the plotted chances, and the distances of the ages that settle the last for five families. | the same, for the seven families | `seven_all_same`, `seven_first_above`, `seven_last_only`, `seven_after_zeros`, `gumbel_lev_after_zeros`, `logistics_after_zeros`, `normals_after_zeros`; its last sentence, for the Fleming-Harrington estimate, which is the one plotted, `first_age_above` | `OtherMeasuresSquaresFamilies` | that sentence for data with units found failed or in ranges (Turnbull); the code does not use it, as it reads the plotted chances |
| Theorem 17 | The same four cases for the Gamma. | ages above 0 | `gamma_all_same`, `gamma_first_above`, `gamma_last_only`, `gamma_after_zeros` | `OtherMeasuresSquaresGamma`, `OtherMeasuresGammaLaw` | |
| Theorem 26 | For the Exponential and the Rayleigh there is a best answer if and only if some chance at an age above 0 is above 0. | ages of 0 or more, one of them above 0 | `exponential_squares_best_iff`, `rayleigh_squares_best_iff` | `OtherMeasuresSquaresRate` | see below |
| Before Theorem 18, *two ages* | If both chances are inside (0, 1) and the second is the higher, one member passes through both points and is the only best answer. | the seven families | `through_both` | `OtherMeasuresSquaresPoints` | |
| Theorem 18 (1) | The sum of squares is no less than with the nearest chance that each age can have. | any rectangle, also one without end | `squares_over_ranges`, `squares_over_places` | `OtherMeasuresSquaresCeiling` | |
| Theorem 18 (2) | On a rectangle the sum of squares is above a parabola with the page's `H`. | the seven families, and one number for the Exponential and the Rayleigh | `squares_above_parabola` | `OtherMeasuresSquaresCeiling` | |
| Theorem 18 (3) | If `H` is positive definite, it is at least `S(c) - ∇S H⁻¹ ∇S / 2`. | the same | `squares_in_valley`, `squares_in_valley_one` | `OtherMeasuresSquaresCeiling` | |
| After Theorem 18 | What the code has for a small rectangle; the highest values 0.61, 0.17 and 0.60 of `3 \|φ φ'\| + \|φ''\|`, and the number of the code for a range; the corner that is covered by `(m, b)`, and what `z` is between on a cell of it. | the laws of the seven families | `squares_over_small`; `change_normal`, `change_logistic`, `change_smallest`, `change_largest`, `change_of_range`; `corner`, `corner_cell` | `OtherMeasuresSquaresCeiling`, `OtherMeasuresSquaresNumbers` | that a run of the code covers the plane, and the rounding |

**Found on the page.** Nothing false that a fit can meet. Three places to put right:

- *Theorem 26* needs a plotted age above 0. With every age at 0 the sum of squares is the same for all members, so all are best, though no chance at an age above 0 is above 0 (`all_at_zero`). No fit meets this: the package refuses a failure at age 0, and data without a failure. A unit withdrawn at 0 is taken, beside ages above 0.
- *Theorem 8*, in the same way: if every row is a unit still running at age 0, all rates are as good as each other. Said as "exactly one best answer", as here, it is true of all rows.
- *After Theorem 18* the page had the numbers 0.61, 0.17 and 0.60 from a computation, "not enclosed". They are now proven.

All three are put right on the page.

**Proofs that are not the page's.**
- Theorems 16 and 17 are proven once, for any set of members of which five things are known (`Spans`): that it has every step and every flat law for a limit, that it leaves the flat laws with chances that turn up with the age, and that it has no other limits. The seven families (`members_span`) and the Gammas (`gammas_span`) are such.
- For the Gamma the law gathers about its shape by the size of its variance (`near_shape`), and not by the slope of `ψ`.
- In Theorem 12 no sequence is taken: each constant is worked out, and the members and limit laws that are not low are in a closed and bounded set (`in_a_box`).
- In Theorem 10 the rows from two ages are strictly concave together: for the Exponential by the first two, for the Rayleigh by the first and the last.
- In Theorem 14 each row of `U` is held below its tangent plane, on the right one of its two linear functions; so the slope of `U` in `t` is that of `V`, which has one on both sides of 0.
- In Theorem 18 (2) each row is held above its own parabola, and the rows are summed.

**Tried against the package**, on random samples:
- the measure of Theorem 6 beside `neg_mean_D` of nine families, 300 samples: the same to 3e-16 of its size;
- the rules of Theorem 7 beside `spacings_proof.best_exists`, 1598 samples and families: the same answer in all;
- the rule of Theorem 25 beside the sign of the slope of `neg_mean_D` at a rate next to 0, 784 windows: the same in all;
- the sum of squares beside `mse_fun`, and the rules of Theorems 16, 17 and 26 beside `squares_proof.best_exists`, 600 samples of ten families: the same sum to 2e-15, and the same answer in all;
- the slopes and `H` of Theorem 18, with the `D` and `Q` of the code, beside `_Plane.squares` and `_Plane.bends`: the same to 3e-16.
- the measure of Theorems 10 to 12, by `(a, b, s)`, beside `neg_mean_D` of the ages less the offset, 1494 samples of five families: the same to 3e-13 of its size;
- `U` and `V` of Theorems 13 to 15 beside `_Offsets.above`, 150 pieces: the same to 5e-15, and `U` above the measure at a member of each piece.
