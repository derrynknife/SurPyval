# gamma_direct.rst in Lean

`T` stands for `∀ k, 0 < k → ∀ s, Tilted k s` (`GammaBetaGompertzTilts.lean`): the inequality that Lemma 8 of gamma_beta_gompertz.rst asks for. That it holds is Theorem 19 of that page, whose
proof rests on a computation. Until that is in Lean, a theorem with `T` as a hypothesis is a *part*.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| The unknowns | `log k - ψ(k) = ∫ η(t) e^{-kt} dt`, `1/2 < β < 1`, `A` falls from 1 to 1/2, and `e^{-P} / N` is the density of `log x` | none | `log_sub_psi`, `beta_bounds`, `gamma_spread_falls`, `gamma_spread_at_zero`, `gamma_spread_at_infinity`, `gammaDens_scaled`, `gammaSurv_scaled`, `integral_core` | `GammaDirectDigamma.lean`, `GammaDirectScale.lean` | |
| Lemma 1 | The first three slopes of a failure's part and of a running unit's, along any line, and `-1/√12 ≤ k A'(k) ≤ 0` | one unit | `slope_one`, `slope_two`, `slope_three`, `spread_slope_bounds`, `running_slopes` | `GammaDirectSlopes.lean`, `GammaDirectDigamma.lean`, `GammaDirectRunning.lean` | |
| Before Theorem 1 | `s ≥ 0`, 0 only where all are at one age, and then no Gamma is the best | failures at known ages, any weights | `gamma_failed_one_age` | `GammaDirectFailed.lean` | |
| Theorem 1 | One best Gamma: the mean `x̄` and the one shape with `log k - ψ(k) = s` | failures at known ages, two different ones, any weights | `gamma_failed_one_best` | `GammaDirectFailed.lean` | |
| Theorem 1 | Newton's steps fall, never pass the root, and are off by at most 0.29, 0.025, 1.8e-4, 9e-9, 3e-17 | the same | `gamma_failed_steps` | `GammaDirectFailed.lean` | |
| Theorem 1 | How far below the highest the log-likelihood is at any `u ≥ u*` | the same | `gamma_failed_ceiling` | `GammaDirectFailed.lean` | |
| Theorem 2 (i) | There is a best Gamma exactly where failures are at two ages or some unit runs on beyond theirs | failures, one at least, and units still running, any weights | `gamma_running_best_iff` | `GammaDirectBest.lean` | |
| Theorem 2 (i) | Then `L → -∞` on every way out, and one point alone has no slope: the best answer, a strict peak | the same | `gamma_running_one_best` | `GammaDirectBest.lean` | `T` is a hypothesis (for the one point; the ways out are `gamma_ways_out`, without it) |
| Theorem 2 (ii) | The steps of the page go to the best answer from any start | the same | `gamma_climb_arrives` | `GammaDirectBest.lean` | `T` is a hypothesis |
| Theorem 2 (ii) | Where the `w_i` are above 1e-9, in the end `t = 1`, `M = H`, and the distance is squared | the same | `gamma_climb_squares` | `GammaDirectBest.lean` | `T` is a hypothesis |
| Lemma 2 | In a move of the length `1 / (500 q)` at most the third slope of one unit is at most `1030 q³ R` | one unit | `third_failed`, `third_running_one`, `third_running_two` | `GammaDirectUnit.lean` | |
| Theorem 3 | One look: a best answer within `ρ`, higher by `γ² / μ` at most | as Theorem 2 | `gamma_one_look`, `least_eigenvalue` | `GammaDirectLook.lean` | `T` is a hypothesis |
| Corollary 1 | One `R` for all the units still running up to an age | as Theorem 2 | `rTwo_rises`, `rOne_rises`, `rOne_le_rZero`, `gamma_one_look_fewer` | `GammaDirectLook.lean` | `T` is a hypothesis (in the last) |
| Lemma 3 | What the sums over the pieces are off by | | | | not yet in Lean |
| Corollary 2 | Theorem 3 with that allowed for | | | | not yet in Lean |

**Tried against the package.** `gammaLogLik` written out in Python (the density, and its integral beyond a running unit's age) against `Gamma.fit(...).log_likelihood_at` on 12 random samples of 4 to 11
units with weights 1 to 3, at the fit and away from it: the same to a share of 1e-14. The slope in `(κ, θ)` from differences of it is 0 at the package's fit, to 4e-7, and that of the package's look
(`fitters/direct_gamma.py`) elsewhere, to 4e-8. The first length and the halving (`firstLen`, `Climb.Enough`) are those of `_climb` there, but for its allowance for rounding.

**Not theorems of Lean.** What rounding does (the page says so too); that `ε` is some 1e-19 for the net that is used, which is worked out in the program.

**Found wrong on the page:** nothing so far. In the proof of Lemma 2 the bound of `N_τ / N` can be had at once from the slope of `log N` in `κ`, which is between -1 and -1/2.
