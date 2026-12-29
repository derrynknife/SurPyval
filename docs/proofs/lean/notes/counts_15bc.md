# counts.rst in Lean, Theorems 15b and 15c

Read: READY at ac73337cc

The other theorems of the page are in `counts.md`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 15c | If the ceilings on ranges of `c` from 0 to `c*` are at most `l₀ + δ`, there is a best law with two stages, and none is above that. | as in Theorem 9: failures at known ages and in ranges, units still running; one that failed, and a row that does not allow a failure right after age 0 | `two_stages_ceiling` | `CountsCeilingStages` | (The rounding, and that a run of the code has such numbers: see below) |
| Theorem 15c, one range | Between `x₀` and `x₁` the log-likelihood is at most the ceiling of Theorem 15 with the page's `K`. | the same | `two_stages_range` | `CountsCeilingStages` | |
| Theorem 15c, next to `c = 1` | The log-likelihood is at most that of the Exponential with the smaller rate, and `- N log (1 - ε)`. | the same | `two_stages_next_to_one` | `CountsCeilingStages` | |
| Theorem 15b | The same for a BetaGeometric, with ranges of `θ` from 0 to 1 and of `φ = 1 / θ` from `φ*` to 1. | as in Theorem 6 (b): any rows with late entry, one that ends, and one from the start that passed its first trial | `betaGeo_ceiling` | `CountsCeilingBetaBest` | (The rounding, and that a run of the code has such numbers: see below) |
| Theorem 15b (i) and (ii) | On a range of `θ`, or of `φ`, the ceiling with the page's `K`. | the same | `betaGeo_theta_ceiling`, `betaGeo_phi_ceiling`; the bend of any row `betaGeo_row_bend` | `CountsCeilingBetaBest`, `CountsCeilingBeta` | |
| Theorem 15b, *the best* `π` | A number at which the page's slope is at most 0 at the largest `θ` is above every best `π` of the range; and one with the latest trials below. | the same | `betaGeo_best_below`, `betaGeo_best_above` | `CountsCeilingBetaBest` | |
| Theorem 15b (iii) | The bound next to `φ = 0`, by the rows that start late and end, or else in its closed form over `w`. | the same | `betaGeo_near_late`, `betaGeo_near_early` | `CountsCeilingBetaBest` | |

**What the hypotheses are.** They are the numbers that the code has when it says `"verified"` (`StageRange`, `ThetaRange`, `PhiRange`). At each end of a range it is a number that the log-likelihood does not pass there, and need not be the highest value itself: the code has it from Lemma 4 (`best_from_above`), with the rounding added. `K` may be
larger than the page's, `l₀` smaller than the log-likelihood of the fit, and `l₁` larger than that of the best Exponential: the code moves each of them that way.

**Left out:** the rounding, for which the page assumes that the allowance is enough; that the ranges run out where the rates are some thousands apart; and that a run of the code has such numbers whenever it says `"verified"`, which was read and is not proven.

**Proofs that are not the page's.**
- Lemma 5 is used without second derivatives: `f > 0` has a convex log exactly if every `e ^ (α x) f x` is convex, and sums and integrals of convex functions are convex (`Bends`, `BendsOn`).
- The limits for the best `π` are had by comparing the likelihood at two `π`, without slopes.
- In (iii) every row is held to a log of at most 0. The page says so of the rows that start late and end only. It is true of all, and the code uses it: with such a row it leaves the others out.

**Tried against the package.** The formulas as they stand in Lean, worked out in Python, beside `_chord_ceiling.over_ranges`, and `_Rows` of `_hypoexponential_maximum.py` and `_beta_geometric_maximum.py`, on 300 random samples of 2 to 8 rows of every kind: the log-likelihoods the same to 2e-14 of their size, the three `K` to 1e-14, the ceiling to 3e-16. The code's two limits for
the best `π` meet the conditions of `betaGeo_best_below` and `betaGeo_best_above` in all 300; its `φ*` those of `betaGeo_near_late` or `betaGeo_near_early` in every case in which it finds one; and the bound next to `c = 1` held in all.

Found wrong on the page: nothing.
