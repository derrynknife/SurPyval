# direct_moments_and_spacings.rst

Read: READY at 99ee9bede

`G`, `psi`, `P`, `start`, `step` and `after` are the page's. The law of a member of a family is a measure on the ages, and its mean and variance are the
integrals of that measure: no formula for a moment is taken as given.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The curve `G` has these three slopes, with these signs, bounds and values at 0 and 1. | Any `t > 0` | `weibull_moment_curve` | `DirectMomentsCurve.lean` | |
| Lemma 2 | The root of `G` is strictly concave, 0 at 0, and starts with the slope `π / √6`. | `t ≥ 0` | `weibull_moment_root_concave` | `DirectMomentsCurve.lean` | |
| Theorem 1 | There is one root, and five steps from the start leave at most `2.3e-17` of it. | Any `c > 0` | `weibull_moment_steps` | `DirectMomentsWeibull.lean` | |
| "As a product" (no number) | The gamma functions as a product whose factors are all above 1. | `t ≥ 0` | `weibull_moment_product` | `DirectMomentsSeries.lean` | |
| Lemma 3 | `G` as a sum by powers, and how much is left after a term. | `0 ≤ t < 1` | `weibull_moment_series` | `DirectMomentsSeries.lean` | |
| Theorem 2 | The root moves by between a half and the whole of the part by which `c` moves. | Any `c > 0` | `weibull_moment_root_slope`; without a second order term `weibull_moment_root_moves` | `DirectMomentsWeibull.lean` | |
| Lemma 4 | The curve `P` is these two sums; it rises, bends up, and has these values and this bound on its bend. | `0 ≤ s < π²` | `loglogistic_moment_curve` | `DirectMomentsTangent.lean` | |
| Theorem 3 | There is one root, and four steps from the start leave at most `1.7e-18` of it. | Any `p` between 0 and 1 | `loglogistic_moment_steps` | `DirectMomentsLogLogistic.lean` | |
| Theorem 4 | The root moves by between `8 / π²` and the whole of the part by which `p` moves. | The same | `loglogistic_moment_root_slope` | `DirectMomentsLogLogistic.lean` | |
| "A shape near 2" (no number) | The shape is at least `(8 / π²) (1 - p)` above 2. | The same | `loglogistic_shape_above_two` | `DirectMomentsLogLogistic.lean` | That `1 - p > 1 / n` for `n` ages: it is Theorem 8 in other words, not written out |
| Theorem 5 | The matrix of second slopes is below 0 in every direction; there is one best answer; Newton's halved steps reach it from any start, and in the end square the distance. | Seven families; failures at two different ages, or two or more at one age and a unit found failed before it or running after it; any censored units | `spacings_newton`, `spacings_one_best`; the steps for any such function `halved_newton_arrives`; the rows `rows_hill`; the families' distribution functions `weibull_ff`, `loglogistic_ff`, `lognormal_ff`, `normal_ff`, `logistic_ff`, `gumbel_ff`, `gumbel_lev_ff` | `DirectSpacingsFit.lean`, `DirectSpacingsNewton.lean`, `DirectSpacingsRows.lean` | |
| Lemma 5 | The second slope of the log of the chance of a range is minus the mean of something above 0. | Any law whose log density bends down; two ends, or one | `range_second_slope`, `left_second_slope`, `right_second_slope` | `DirectSpacingsLaw.lean` | |
| Theorem 6 | In one window the product of spacings is the likelihood of the made-up rows, each seen only in the window. | Any distribution function; a window with or without each end | `spacings_window`; without the logs `spacings_product_window` | `DirectSpacingsWindow.lean` | |
| Theorem 7 | For just the pairs named there is one member with the mean `m` and the variance `v`, and it is the one given. | Any `m`, and `v > 0` | `weibull_one_member`, `loglogistic_one_member`, `lognormal_one_member`, `normal_one_member`, `logistic_one_member`, `gumbel_one_member`, `gumbel_lev_one_member` | `DirectMomentsOne.lean`, with the moments in `DirectMomentsLaws.lean` | |
| Theorem 7, the data of a Beta | Ages between 0 and 1, not all alike, have a variance above 0 and below `m (1 - m)`, `m` their mean: so there is a Beta with their mean and variance. | failures at known ages between 0 and 1, with counts or weights | `beta_variance_room` | `FailuresAlone` | |
| | | | `gamma_one_member`, `exponential_one_member`, `rayleigh_one_member`, `uniform_one_member`, `beta_one_member` | `DirectMomentsOthers.lean` | |
| | | | `inverse_gaussian_one_member`, `birnbaum_saunders_one_member`, `birnbaum_saunders_other_form` | `DirectMomentsRoots.lean` | |
| | | | `poisson_one_member`, `geometric_one_member`, `negative_binomial_one_member`, `beta_geometric_one_member` | `DirectMomentsCounts.lean` | |
| Theorem 8 | The variance over the squared mean is below the number of units less 1, and what follows for a LogNormal and a Weibull. | Two units or more, ages above 0, counts (or weights) of 1 or more | `sample_moments_bound` | `DirectMomentsWeibull.lean` | |

## How it is put

- In Theorem 5 the law is any `Law`: a smooth log density with a second slope below 0. `Family` says which law, and whether it is of the age or of its log. The measure `Data.measure`
  is the page's sum, with the distribution function and the density of the family by the age. The ages of a life are above 0 (`Fits`): a unit still running at 0 adds nothing and is left out first, as on the
  page on other measures.
- A LogLogistic of a shape of 2 or less, and a BetaGeometric with `a` of 2 or less, have no variance. That is proven too, so that "exactly one member" is among all of the family.
- In Theorem 7 the Rayleigh is the Weibull of the shape 2 (`rayleigh_ff` has the package's distribution function), and the BirnbaumSaunders is made from a normal law (`birnbaum_saunders_ff`).

## Tried against the package

The densities, distribution functions and probabilities, written out again from the Lean files, are those of the package to `1e-14` of themselves (`df`, `ff`; the seven families of the spacings on 40 random samples,
the ten others at 30 random places). The parameters of Theorem 7 are those of `from_moments` to `1e-13`. The measure of Theorem 5 is not higher at four points next to the fit of `how="MPS"` than at it, on
280 random samples with censored units and ties.

## Not theorems

What the page says of rounding; the remark that a known offset moves the mean alone; that the start of Theorem 1 was never found below 0.58 of the root; the number of steps of the spacings; how far the fit in hand can be from the best (that rests on
Theorems 5 and 6 of the likelihood page).

## Found wrong on the page

Nothing.
