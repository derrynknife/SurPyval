# Proofs That a Fit Has a Solution (`docs/Proofs That a Fit Has a Solution.rst`)

Read: READY at 847cc23d7

Every theorem and lemma of the page is here, but for one remark in Theorem 4 (below), for any mix of failures at known ages, units still running, units found failed and
ranges, with any weights above 0, and no truncation, as on the page.

It is proven once for any law of the line whose log density has a slope that falls strictly (`Law`), and once for any family of
such a law in its own parameters (`Family`). The eight families of the page are members, each with SurPyval's own distribution
function, density and parameters: `weibull_member`, `lognormal_member`, `loglogistic_member`, `normal_member`,
`logistic_member`, `gumbel_member`, `gumbellev_member`, `discreteweibull_member` (`FirstPageMembers.lean`). So each theorem
`family_...` holds for each of the eight; Theorems 2 and 3 are also written out by name.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The log of the chance of an interval is strictly concave in its two ends, one of which may be infinite. | Any `Law` | `interval_log_concave`, `below_log_concave`, `above_log_concave` | `FirstPageLaw.lean` | |
| Lemma 2 | The density is at most `A e^(-B abs(w))`, and an interval all of it `D` or more from 0 has a chance of at most `(2 A / B) e^(-B D)`. | Any `Law` | `law_tails` | `FirstPageLaw.lean` | |
| Theorem 1 | The log-likelihood is concave in `(a, b)`; strictly, with one peak at most and no other flat point, if there is a failure at a known age or the finite ends of the ranges are not all one time. | Any rows | `first_concave`, `first_strict_concave`, `first_only_peak`; for a family `family_only_peak` | `FirstPageRows.lean`, `FirstPageFamilies.lean` | |
| Theorem 2 | There is a best answer exactly if no one age explains every row, and only one. | Any rows, with a failure at a known age or a range with two finite ends | `first_best_iff`, `first_one_best_iff`, `first_level_compact`; for a family `family_best_iff`, `family_best_exists_iff`; by name `weibull_page_best_iff`, `lognormal_page_best_iff`, `loglogistic_page_best_iff`, `normal_page_best_iff`, `logistic_page_best_iff`, `gumbel_page_best_iff`, `gumbellev_page_best_iff`, `discreteweibull_page_best_iff` | `FirstPageExists.lean`, `FirstPageFamilies.lean`, `FirstPageMembers.lean` | |
| Theorem 3 | There is a single best answer exactly if no one age explains every row and the units found failed have the later mean time. | Units found failed and units still running only | `looked_best_iff`, `looked_level_compact`; for a family `family_looked_iff`; by name `weibull_page_looked_iff`, `lognormal_page_looked_iff`, `loglogistic_page_looked_iff`, `normal_page_looked_iff`, `logistic_page_looked_iff`, `gumbel_page_looked_iff`, `gumbellev_page_looked_iff`, `discreteweibull_page_looked_iff` | `FirstPageLooked.lean`, `FirstPageFamilies.lean`, `FirstPageMembers.lean` | |
| Theorem 4 | A climb with halved steps converges to the best answer: from any start where Theorem 2 gives one, and from any start better than every flat law where Theorem 3 does. The halving stops at each step. | As in Theorems 2 and 3 | `climb_to_best`, `climb_to_best_looked`, `climb_halving_stops`, `climb_converges`, in any parameters that are one-to-one with `(a, b)` and smooth both ways; for a family in its own parameters `family_climb`, `family_climb_looked` | `FirstPageClimb.lean`, `FirstPageFamilies.lean` | (That a start better than every flat law exists is inside the proof of `looked_best_iff` and has no theorem of its own) |
| Theorem 5 | If the slopes at some points have 0 between them, the log-likelihood is nowhere above that mix of its tangent planes; and the form with slopes only. | Any concave function, any number of parameters and points | `ceiling_of_slopes`, `ceiling_of_slopes_only` | `FirstPageCeiling.lean` | |
| Theorem 6 | With slopes computed to within `ρ`, the log-likelihood is nowhere further above the fit than `max_j (abs(G0 - Gj) + 2 ρ) abs(pj)` (`model.maximum_gap`). | Any concave function, any number of parameters; for the families of the page `family_gap` | `fit_gap`, `fit_gap_units`, `slopes_in_units`; `family_gap` | `FirstPageCeiling.lean`, `FirstPageFamilies.lean` | (That each slope is computed to within `ρ` is the premise, as on the page: it is about rounding) |
| Corollary of Theorem 6 | Further than `B / r` from the fit the log-likelihood is lower than at the fit; so there is a highest point in that ball if the ball is in the parameter space, which the corners of a simplex show. | The same | `fit_ball`, `fit_ball_highest`, `simplex_holds_ball`, `fit_verified` | `FirstPageCeiling.lean` | |
| Beside the page: failures alone | The mean of the ages and the root of their mean square distance from it are the one best Normal; those of the log ages are the one best LogNormal. At one age alone the log-likelihood of a Normal has no upper limit. | Failures at known ages, with counts or weights; two different ages for the first | `normal_failures_best`, `lognormal_failures_best`, `failures_one_age_no_limit` | `FailuresAlone.lean` | |

## How the statements read

- The page asks for a continuous second slope of the log density. Only Theorem 4 uses it; the others need a slope that falls
  strictly.
- The proof of Lemma 1 is another one than the page's: the second slope of the log of the chance along a line of intervals is below
  0, by three inequalities between a density and a chance.
- "The matrix has all its eigenvalues between two numbers" is `Between`. "A regular simplex" is `d + 1` points of length 1, all as
  far from each other (`RegularSimplex`); that any two have the inner product `-1 / d` is shown.
- A unit still running at age 0 is taken out of the rows for a law of the log (`Units.Empty`), and a range from age 0 begins at
  `-∞`, as on the page.
- A row of a DiscreteWeibull that failed at the count `k` is the range from `k - 1` to `k` (`Units.ofCount`; `discrete_lik` shows that
  the likelihoods are the same).

## Tried against the package

- The log-likelihood of `Units` in `(a, b)`, worked out in Python from the formulas of these files, against
  `model.log_likelihood_at` at random parameters: 819 fits of the eight families, with every kind of row and counts. The largest
  relative difference is 4e-13.
- The conditions of Theorems 2 and 3 against the package: 1,598 random data sets, of which 819 fits are `"verified"` with
  `maximum_exists` true and 779 are refused with `NoFiniteMaximumError`. In every one the condition says the same.
- `ceiling` in `surpyval/utils/maximum_proof.py`, read beside `InHand`, `gap`, `reach` and `fit_verified`: the points, the check on the
  slopes, the allowance `ρ = η / (4 d)`, the number and the simplex are the same.

- With weights the package first scales them to the average 1, so its log-likelihood is that of `Units` times a number. The best answer
  is the same.

## Found wrong on the page

Nothing.

## Of use to other pages

`below_plane` (a concave function lies below its tangent plane), `RegularSimplex.reaches`, `zero_is_mix`, `simplex_holds_ball`
(`FirstPageCeiling.lean`); `climb_converges` (`FirstPageClimb.lean`); `law_tails` (`FirstPageLaw.lean`); and `Family`
(`FirstPageFamilies.lean`), for any other family in the location and the scale of a law with a strictly concave log density.
