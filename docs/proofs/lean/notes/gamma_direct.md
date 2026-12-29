# gamma_direct.rst in Lean

Read: READY at f6a701834

That there is no more than one point without a slope is Theorem 19 of gamma_beta_gompertz.rst: `gamma_one_peak` in `GammaRunningTilts.lean` (see `gamma_beta_gompertz_one_peak.md`).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| The unknowns, and *A unit that nearly all of its kind outlast* | The means over all ages: `E[σ] = E[ρ] = E[σρ] = 0`, `E[σ²] = A`, `E[ρ²] = 1/q²`, `ρ = √k e / q` | one law | `whole_means` | `GammaDirectSums.lean` | |
| The unknowns | `log k - ψ(k) = ∫ η(t) e^{-kt} dt`, `1/2 < β < 1`, `A` falls from 1 to 1/2, and `e^{-P} / N` is the density of `log x` | none | `log_sub_psi`, `beta_bounds`, `gamma_spread_falls`, `gamma_spread_at_zero`, `gamma_spread_at_infinity`, `gammaDens_scaled`, `gammaSurv_scaled`, `integral_core` | `GammaDirectDigamma.lean`, `GammaDirectScale.lean` | |
| Lemma 1 | The first three slopes of a failure's part and of a running unit's, along any line, and `-1/√12 ≤ k A'(k) ≤ 0` | one unit | `slope_one`, `slope_two`, `slope_three`, `spread_slope_bounds`, `running_slopes` | `GammaDirectSlopes.lean`, `GammaDirectDigamma.lean`, `GammaDirectRunning.lean` | |
| Before Theorem 1 | `s ≥ 0`, 0 only where all are at one age, and then no Gamma is the best | failures at known ages, any weights | `gamma_failed_one_age` | `GammaDirectFailed.lean` | |
| Theorem 1 | One best Gamma: the mean `x̄` and the one shape with `log k - ψ(k) = s` | failures at known ages, two different ones, any weights | `gamma_failed_one_best` | `GammaDirectFailed.lean` | |
| Theorem 1 | Newton's steps fall, never pass the root, and are off by at most 0.29, 0.025, 1.8e-4, 9e-9, 3e-17 | the same | `gamma_failed_steps` | `GammaDirectFailed.lean` | |
| Theorem 1 | How far below the highest the log-likelihood is at any `u ≥ u*` | the same | `gamma_failed_ceiling` | `GammaDirectFailed.lean` | |
| Theorem 2 (i) | There is a best Gamma exactly where failures are at two ages or some unit runs on beyond theirs | failures, one at least, and units still running, any weights | `gamma_running_best_iff` | `GammaDirectBest.lean` | |
| Theorem 2 (i) | Then `L → -∞` on every way out, and one point alone has no slope: the best answer, a strict peak | the same | `gamma_running_one_best` | `GammaDirectBest.lean` |  |
| Theorem 2 (ii) | The steps of the page go to the best answer from any start | the same | `gamma_climb_arrives` | `GammaDirectBest.lean` |  |
| Theorem 2 (ii) | Where the `w_i` are above 1e-9, in the end `t = 1`, `M = H`, and the distance is squared | the same | `gamma_climb_squares` | `GammaDirectBest.lean` |  |
| Lemma 2 | In a move of the length `1 / (500 q)` at most the third slope of one unit is at most `1030 q³ R` | one unit | `third_failed`, `third_running_one`, `third_running_two` | `GammaDirectUnit.lean` | |
| Theorem 3 | One look: a best answer within `ρ`, higher by `γ² / μ` at most | as Theorem 2 | `gamma_one_look`, `least_eigenvalue` | `GammaDirectLook.lean` |  |
| Corollary 1 | One `R` for all the units still running up to an age | as Theorem 2 | `rTwo_rises`, `rOne_rises`, `rOne_le_rZero`, `gamma_one_look_fewer` | `GammaDirectLook.lean` |  |
| Lemma 3 (i) | A sum over Gauss's twelve places on a piece is off by at most `ε(ϱ)` times the integral of `Π^p e^{-P}`, that for `h` by `ε(ϱ)` of itself | one piece of the net, or a shorter one inside it | `piece_products`, `piece_heavy` (`gauss_error`) | `GammaDirectPieces.lean`, `GammaDirectGauss.lean` | the twelve places and weights are taken as a rule that is exact up to the degree 23 (`Rule`); that the numbers in the program are such a rule is not shown |
| Lemma 3 (ii) | What is beyond the ends of the net is nothing beside the rest | a net with `P ≥ 60.5` at its left end, and 60.5 more than at the last unit at its right end | `sums_beyond`, `sums_before` | `GammaDirectNet.lean` | |
| Lemma 3 (ii) | So the slope of a running unit is off by `75 q (ε' R + 1e-20)` at most and its second slopes by `900 q² (ε' R + 1e-20)` | one unit | `beyond_off`, `before_off` | `GammaDirectSums.lean`, `GammaDirectOff.lean` | |
| Corollary 2 | Theorem 3 with that allowed for | as Theorem 2 | `gamma_one_look_sums`, `slopeLen_le`, `half_by_sums` | `GammaDirectLookSums.lean` |  |
| Corollary 2 | `R` by its sums, and the number of Corollary 1 for a group of units by its sums, are not too small by more than a share 0.001 and `1e-15` a unit | one unit, or a group; the means of `Π` at most 700 | `rowR_off`, `rZero_off`, `rLast_off` | `GammaDirectLookSums.lean` | |

**Tried against the package.** `gammaLogLik` written out in Python (the density, and its integral beyond a running unit's age) against `Gamma.fit(...).log_likelihood_at` on 12 random samples of 4 to 11
units with weights 1 to 3, at the fit and away from it: the same to a share of 1e-14. The slope in `(κ, θ)` from differences of it is 0 at the package's fit, to 4e-7, and that of the package's look
(`fitters/direct_gamma.py`) elsewhere, to 4e-8. The first length and the halving (`firstLen`, `Climb.Enough`) are those of `_climb` there, but for its allowance for rounding.

The net of the package at 400 shapes from 1e-3 to 1e8: `P` is 61.08 or more at its left end and 60.63 or more above that of the last unit at its right end, 0 is one of its places, and `ε` is 3.8e-19 at most, so it is a `Net` as `sums_beyond` and `sums_before` ask.
The package's slopes of a running unit (`_cut_off`) against `Means.one` and `Means.two` of the means by quadrature, 60 shapes and ages: the same to 3e-14.

**Not theorems of Lean.** What rounding does (the page says so too), and the two sums of *What rounding does* by `D` and `s`, which are plain algebra; that `ε` is some 1e-19 for the net that is used, which is worked out in the program.

**Found wrong on the page.** Corollary 2, last sentence: "the sums for `R` itself are off by a share below 1e-3". Not so for a unit before the left end of the net: its `R₂` is above 0 (some 1e-24) and its sum is 0. The program is right: it adds 1e-15 for each unit. The page says so now. `rowR_off` is the true statement.

In the proof of Lemma 2 the bound of `N_τ / N` can be had at once from the slope of `log N` in `κ`, which is between -1 and -1/2.
In the proof of Lemma 3 (ii) the mean of `Π²` over all ages is at most `(1 + β)² + A ≤ 5`, which is simpler than the page's 7.15.
