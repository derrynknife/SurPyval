# regressions_by_moments.rst in Lean

Read: READY at 0245797f1

Files that begin with `RegressionsByMoments`. The data are finitely many rows: `n i` units (a weight above 0, not necessarily a
whole number, unless said) that failed at the known age `x i > 0` with the covariates `z i`, and condition (R), `FullRank`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 | Equation (1) has exactly one solution; it is the lowest point of `Q`, which is strictly convex and rises without limit in every direction. | Any | `moments_one_answer`, `moments_iff_lowest`, `moments_strictly_convex`, `moments_rise` | `OneAnswer` | |
| Theorem 2 | Where `s = K λ < 1`, no log of a fitted mean is further from that of the solution than `-log(1 - s)`; as a factor `1 / (1 - s)`; and the distance in the length of `A`. | Any | `moments_off_rows`, `moments_off_factor`, `moments_off_length` | `HowFar` | |
| Theorem 3 (a) | A share of at most `min(1, 1/s)` of Newton's step is always taken, so the share is never below `min(1, 1/(2s))`. | Any | `moments_step_taken`, `moments_share_ge` | `Newton` | |
| Theorem 3 (b) | From `s ≤ 1/4` all steps are whole, the next `s` is at most `e^s (e^s - 1 - s) ≤ 0.70 s²`, and the five numbers. | Any | `moments_step_whole`, `moments_off_next`, `moments_off_square`, `moments_off_numbers` | `Newton`, `Arrive` | |
| Theorem 3 (c) | `s ≤ 1/4` is reached after at most `64 K̄² (Q(start) - Q(best))` steps, and there is such a `K̄`. | Any | `moments_reach`, `moments_steps_bound`, `moments_wide_bounded` | `Arrive` | (`K̄` is the least upper bound of `K`; that some place reaches it is not said, and not needed) |
| Theorem 3, first sentence | The steps come to the solution from any start. | Any | `moments_newton_arrives` | `Arrive` | |
| Theorem 4 | The mean of the ratios is 1. If `V > 0`, exactly one shape has the variance `V` in the model, that of the equation of the page. `V = 0`, and there is no shape, exactly if the covariates explain every age. | Any | `moments_ratio_mean`, `moments_model_mean`, `moments_one_shape`, `moments_shape_equation`, `moments_no_variance_iff`, `moments_shape_iff` | `Shape` | (The variance of the model is the integral over the density, so the moments of a Weibull are proven too) |
| Theorem 4, "five steps give it" | Five steps leave at most `2.3e-17` of the shape's inverse. | Any | `moments_shape_in_five`, from `moments_shape_five_steps` | `Filled`, `Shape` | |
| Theorem 5 | The product of the spacings of the ages brought to the covariates 0 has exactly one best Weibull exactly if the covariates do not explain every age, and every other top is ruled out. | Weights of 1 or more | `moments_spacings_iff`, `moments_spacings_one_peak` | `Spacings` | |
| Theorem 5, if they do | There is no best one with more than one unit; with one unit the best ones are those with the median at its age, one scale at each shape, and (R) allows no covariate. | The same | `moments_spacings_none`, `moments_spacings_line` | `Spacings` | |
| Theorem 5, Newton's steps | The steps of the page on moments and spacings, halved where they overshoot, reach the best one from any start; from some step on they are whole and square the distance, but for a factor. | The same | `moments_spacings_steps` | `Climb` | (By `halved_newton_arrives` and `rows_hill` of `direct_moments_and_spacings.rst`, which take weights that are not whole. The place is `(beta log alpha, beta)`. That the measure is the likelihood of made-up rows (Theorem 6 of `other_measures.rst`, here for failures alone) is `moments_spacings_rows`) |
| Theorem 6 | With one covariate the product of the spacings of all units in one line is 0 at every slope at which two units meet, whatever `mu` and `b`; it has a peak between each two neighbouring ones; so with `m` of them there are at least `m - 1` peaks. | 2 units or more, no two of which agree in both the covariate and the age; the covariate does not explain every age | `moments_line_bottom`, `moments_line_peak`, `moments_line_many` | `Peaks` | |
| Theorem 7 | `(alpha, beta, beta c)` of `WeibullPH` is the same law at every `z` as `(alpha, beta, c)` of `WeibullAFT`, the map is one to one, and one is the answer exactly if the other is, by moments and by spacings. | Any; by spacings weights as above | `moments_ph_same_law`, `moments_ph_one_to_one`, `moments_ph_by_moments`, `moments_ph_by_spacings`, with `moments_answer_by_law`, `moments_spacings_by_law` | `Models` | |
| Theorem 8 (a) | With all ages times `k` the scale is times `k`, and the shape and the coefficients stay. | Any | `moments_time_unit`, `moments_time_unit_spacings` | `Models` | |
| Theorem 8 (b) | With the covariates `B z + h` the coefficients are `B⁻ᵀ c`, the shape stays, and the scale is `alpha e^(B⁻ᵀ c · h)`. | Any | `moments_covariate_units`, `moments_covariate_units_spacings` | `Models` | |

Not in Lean: what the page says between its theorems. That is that `-Q` is the log-likelihood of an Exponential
regression and that `K²` is at most one over the least `n r`, what was computed (how many steps samples took, the means of the
shape by simulation, the 44 peaks of one sample), what it says of rounding, that `m = n (n - 1) / 2` if no two slopes agree, and the remark after
Theorem 4 that maximum likelihood has no answer for the same data (Theorem 1 of `regressions.rst`).

## Definitions to compare

- `eta`, `ratio`, `SolvesMoments`: the page's `η`, `r` and equation (1). `momentCost` is `Q`, `bend` its `A`, `wide` its `K`, `lam`
  its `λ`, `off` its `s`, `newton` its `d`, `TakesStep` the test of a share, `path` the places after each step.
- `modelVariance`: the variance of a Weibull with the shape `beta` and the mean 1, by its density (`dens` of `Definitions.lean`).
- `logSpacings`: the page's measure for failures alone. An age that `N` units have counts as one spacing point, and `N - 1` times
  with its density. `neighbours` are the pairs of different ages with none between.
- `lineSpacings`: the page's `M`, with minus infinity for the log of 0; `inOrder` puts the places in order.
- `MomentsAnswer`, `SpacingsAnswer`: what `WeibullAFT.fit(how="MOM")` and `(how="MPS")` return. `LawByMoments`, `LawBySpacings`: the
  same said by the shares still running at given covariates alone.

## Tried against the package

150 random samples of 6 to 39 rows with 1 to 3 covariates and counts of 1 to 3, `WeibullAFT` and `WeibullPH` by moments and by
spacings: the parameters solve (1) and the equation of the variance as defined here to `2e-15`; `sf` of both is `aftSurv` and
`phSurv` to `4e-16`; the parameters of `WeibullPH` are `(alpha, beta, beta c)` to `2e-15`; none of 9,000 places near a fit by spacings has a
higher `logSpacings`; other units of time and of the covariates change the parameters as in Theorem 8 to `3e-13`. The step in the code
is halved by the same test as `TakesStep`, but for an allowance for the rounding of `Q`.

## Wrong on the page

No statement. The numbers of Theorem 3 (b) are right, but they did not follow from each other as printed: from 1.1e-3 the
bound is 6.06e-7 and not 5.2e-7. The page now says that they follow from the numbers before rounding (0.04374, 0.0010145), as Lean
has them.
