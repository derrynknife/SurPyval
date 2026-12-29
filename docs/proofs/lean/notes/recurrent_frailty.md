# recurrent_frailty.rst in Lean

Read: READY at 971d49c08

The page is long; this note is on what is done so far. The files are `RecurrentFrailty*.lean`; the laws of the
frailty and what a cluster adds (`mass`, `psi`) are those of `FrailtyDefinitions.lean`, which the page on the shared
frailty of one event has too.

**The data.** `RecurrentFrailtyData.Watch` is windows, clusters and events. The log of the intensity in the window `i`
is `level i φ + slope i φ * v`, with `level i` and `slope i` linear in the parameters. `lo i = none` is age 0 of a
power law (`v = -∞`). `shared` (`CrowAMSAA`, `Duane`, `CoxLewis`) and `causes` (`CauseSpecificFrailty`) are the page's
models as such data; a theorem on a `Watch` is one on both. `RecurrentFrailtyFinite.CoxData` is `RecurrentCoxFrailty`,
with the weights `1 - j / m` of Efron's ties; `rateLik` and `RecurrentFrailtyPooled.lik` are `pooled_rate`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 | The log of a cluster's integrated intensity is convex in the parameters | shared, causes | `recurrent_log_area_convex` | `RecurrentFrailtyData` | nothing |
| Theorem 1 | With a direction there is a higher point at the same law from every point, whatever the law | shared, causes | `recurrent_none_if_direction` | `RecurrentFrailtyData` | nothing |
| Theorem 1 | The same with a baseline of jumps | `RecurrentCoxFrailty` | `recurrent_cox_none_if_direction` | `RecurrentFrailtyFinite` | nothing |
| Lemma 2 | What a cluster adds is strictly concave in the log of its integrated intensity, for the three laws | any | `recurrent_gamma_bent`, `recurrent_lognormal_bent`, `recurrent_invGauss_bent` | `RecurrentFrailtyConcave` | (that it falls is `psi_falls`; Prékopa's theorem is proved, not quoted) |
| Lemma 3 | `J` is at most `m log m - m + log E[u^(n-m)]` | any law | `recurrent_J_bound` | `RecurrentFrailtyJ` | nothing |
| Lemma 4 | Without a direction the points that are as good as a given one are bounded, over laws with the same bounds of their tails | shared, causes | `recurrent_good_bounded` | `RecurrentFrailtyBounded` | (that the laws have these bounds for `θ ≤ Θ` is `gamma_tails`, `lognormal_tails`, `invGauss_tails` of the other page) |
| Lemma 5 | The events' part less `n_g log A_g` is bounded | shared, causes | `recurrent_rates_bounded` | `RecurrentFrailtyBest` | nothing |
| Theorem 2 | No direction, an event before the end of its window, something watched from age 0 for a power law: a best answer | shared; gamma, log-normal | `recurrent_shared_best` | `RecurrentFrailtyBest` | nothing |
| Theorem 3 | Every event at the last `v` of its cluster, and two events in one: no upper bound | shared; gamma, log-normal | `recurrent_gamma_unbounded`, `recurrent_lognormal_unbounded` | `RecurrentFrailtyUnbounded` | nothing |
| Theorem 4 | A best answer if and only if there is no direction | shared; inverse Gaussian | `recurrent_invGauss_iff` | `RecurrentFrailtyInvGauss` | nothing |
| Theorem 5, there is a highest value | A power law of which nothing is watched from age 0 has a highest point on `b >= 0` | shared, without the condition `b > 0` (`late`); three laws | `recurrent_late_highest` | `RecurrentFrailtyInvGauss` | (that `L` is defined and continuous for every real `b` is `late_range` with `logLik_continuousOn`) |
| Theorem 5, there is none | No best with `b > 0` where at every variance `L < E` on `b >= 0`, or a point with `b < 0` is higher than all of them | as above | `recurrent_late_none` | `RecurrentFrailtyInvGauss` | (the supremum `E` on `b = 0` is taken to be finite) |
| Theorem 6 | At a given variance no other point is flat, or as good, as the best | shared, causes; three laws | `recurrent_strictly_concave`, `recurrent_one_peak` | `RecurrentFrailtyConcave` | (that there is a best one is `recurrent_best_bounded` with one law) |
| Theorem 7 | Data with a strict peak at a variance of 0 and a higher one above 0 | the processes (`power` or not), a baseline of jumps, `pooled_rate` for rates; gamma | `recurrent_two_peaks_process`, `recurrent_two_peaks_cox`, `recurrent_two_peaks_rates` | `RecurrentFrailtyTwoPeaks` | (the remark on Levin and Reeds) |
| Theorem 8, first half | At a held variance a climb converges to the best answer from any start | shared, causes; three laws | `recurrent_climb_converges` | `RecurrentFrailtyClimb`, with `CountsEdges` | a baseline of jumps |
| Theorem 8, second half | With the data of Theorem 7 a climb can be held at the lower peak, in steps or continuous | as Theorem 7 | `recurrent_climb_held` | `RecurrentFrailtyClimb` | nothing |
| Lemma 6 | `ψ` and `J` of the gamma in closed form, the slope of `J`, and which way its parts go | gamma | `recurrent_gamma_adds`, `recurrent_gamma_J`, `recurrent_gamma_J_slope`, `recurrent_gamma_J_parts` | `RecurrentFrailtyUnbounded`, `RecurrentFrailtyJ` | the slope at `θ = 0` itself: its formula is `gammaJ'_zero`, but that it is the one-sided slope there is not said. "Falls" and "rises" are proved as "does not rise" and "does not fall" |
| Lemma 7 (a) | The slope of what a cluster adds in the variance; a bound on `V`; `J` rises from a variance of 0 by at most the integral of the page's rate | log-normal | `recurrent_lognormal_heat`, `recurrent_lognormal_second_ge`, `recurrent_lognormal_near_zero` | `RecurrentFrailtyHeat`, `RecurrentFrailtyNoVariance` | the integral in closed form; that `J` has a slope is not needed. Brascamp and Lieb's inequality is proved for this use, by parts |
| Lemma 7 (b) | `J` rises from a variance of 0 by at most the difference of the highest values of `F` | inverse Gaussian | `recurrent_invGauss_near_zero` | `RecurrentFrailtyBessel` | the equation of the best `B`, below the lemma |
| Lemma 8 | `0 < V <= m`; the slope of `log V` is at most 1 for the gamma, and that of `V` is bounded for the log-normal | gamma, log-normal | `recurrent_gamma_second`, `recurrent_lognormal_second` | `RecurrentFrailtyMoments` | nothing |
| Theorem 9, first form | One ceiling for every variance, from points whose slopes cancel | shared, causes; three laws | `recurrent_ceiling_of_slopes`, from `recurrent_ceiling` and `recurrent_has_slope` | `RecurrentFrailtySlope`, `RecurrentFrailtyCeiling` | (every cluster has a window) |
| Theorem 9, second form | The ceiling that is a plane in the variance too | shared, causes; log-normal, inverse Gaussian | `recurrent_ceiling_plane_of_slopes`, from `recurrent_ceiling_plane` and `recurrent_jointly_concave` | `RecurrentFrailtySlope`, `RecurrentFrailtySpread` | (every cluster has a window) |
| Theorem 10 | A best answer if and only if some source had an event | `pooled_rate`, rates | `recurrent_rates_iff` | `RecurrentFrailtyFinite` | nothing |
| Theorem 11 | A best answer if and only if some source had both, or every source had one trial | `pooled_rate`, probabilities | `recurrent_probabilities_iff` | `RecurrentFrailtyPooled` | nothing |
| Theorem 12, first half | At a given `θ` one mean is flat, and it is the best | probabilities | `recurrent_probabilities_one_peak` | `RecurrentFrailtyPooledCeiling` | nothing |
| Theorem 12, second half | Over the mean and `θ` there can be two peaks | probabilities | `recurrent_two_peaks_probabilities` | `RecurrentFrailtyPooledPeaks` | other data than the page's |
| Theorem 13 | The ceiling from one mean | probabilities | `recurrent_probabilities_ceiling` | `RecurrentFrailtyPooledCeiling` | nothing |
| Theorem 14 | The same as Theorem 2, with types of event | causes; gamma, log-normal | `recurrent_causes_best` | `RecurrentFrailtyBest` | nothing |
| Theorem 15 | A best answer if and only if there is no direction | `RecurrentCoxFrailty`; gamma, log-normal | `recurrent_cox_gamma_iff`, `recurrent_cox_lognormal_iff` | `RecurrentFrailtyFinite` | that the condition is that of `AndersenGill` |
| Theorem 16 | Nothing is more than `lambda^2` above a point near the best, and the best is within `2 lambda` | finite sums of exponentials; gamma, log-normal | `recurrent_near`, with `recurrent_gamma_tame`, `recurrent_lognormal_tame` | `RecurrentFrailtyNear` | the bound on `W` from the jumps' block, below Lemma 8; "The end" |
| Theorem 17 | Concave at a given variance; both forms of Theorem 9 | `Spline`: `SplineNHPP`, with or without covariates and a frailty; three laws, the second form without the gamma | `recurrent_spline_concave`, `recurrent_spline_ceiling`, `recurrent_spline_ceiling_plane` | `RecurrentFrailtySpline` | the paragraph after it, on fits with a best answer |
| Theorem 18 | No direction, an event before the end of its window, something watched from age 0 for a power law: a best answer, with both variances finite | the nested model, `nestedLogLik`; gamma, gamma | `recurrent_nested_best` | `RecurrentFrailtyNestedBest` | (every item has a window) |
| After Theorem 18 | With one variance 0 it is the shared model | nested | `recurrent_nested_no_cluster`, `recurrent_nested_no_item` | `RecurrentFrailtyNested` | the two peaks |
| After Theorem 18 | At given variances the log-likelihood is concave, so tangent planes whose slopes cancel give a ceiling | nested | `recurrent_nested_concave`, `recurrent_nested_planes` | `RecurrentFrailtyNestedBetween`, `RecurrentFrailtyNestedLarge` | that there are slopes is a hypothesis of the second |
| Theorem 18, its two bounds | As numbers, at each variance of the items and of the clusters, whatever the other is | nested | `recurrent_nested_large` | `RecurrentFrailtyNestedLarge` | nothing |
| Lemma 9 | `P` less `c` for each factor is convex in the inverse variances; in a cell `P` is at most its corners and the two terms | nested | `recurrent_nested_between_convex`, `recurrent_nested_between`, with `gammaC_chord`, `digamma_hasDerivAt` | `RecurrentFrailtyNestedBetween`, `RecurrentFrailtyDigamma` | the integral for `F' - 1 / a`: it is a series there, from which it falls |
| Lemma 10 | Next to a variance of 0: `n kappa(delta)`, with `kappa` above 0 and going to 0 | nested | `recurrent_nested_next`, `recurrent_nested_kappa` | `RecurrentFrailtyNestedBetween` | (both variances at once is the first part used twice) |
| Theorem 25 | Where no best variance is 0 the splitting into cells ends, for every `epsilon`, and what it shows is so | nested | `recurrent_nested_cover`, `recurrent_nested_cell`, `recurrent_nested_settled`, `recurrent_nested_tails` | `RecurrentFrailtyNestedCover` | (cells are split into four equal ones; the integration and rounding) |
| Theorem 19 | As Theorem 2, where an event is before the last `v` watched in its cluster and the covariates stay in a cluster | shared; gamma, log-normal | `recurrent_cluster_best` | `RecurrentFrailtyBest` | nothing |
| Theorem 20 | `T` is reached and above 0; a best answer if and only if some point reaches `B`; below `B` where every window is from age 0 and each `I_g = 1` | the data `Ends`; gamma | `recurrent_least_reached`, `recurrent_least_pos`, `recurrent_ends_ceiling` (the bound (*)), `recurrent_ends_gamma_iff`, `recurrent_below_limit` | `RecurrentFrailtyEnds`, `RecurrentFrailtyLimit` | ("Without covariates `T` is the sum of `(v_g - v_0)_+`") |
| "In the fit" of Theorem 20 | From a variance on that meets the page's conditions, with a `T'` not below `T`, the likelihood is below `B`; with the ceilings up to there, there is no best | `Ends`; gamma | `recurrent_ends_tail`, `recurrent_ends_tail_fresh`, `recurrent_ends_refused` | `RecurrentFrailtyRunsOff` | how the code finds the best slope, and rounding |
| Theorem 21 | The Normal regression of the ends has a supremum `B`; a best answer if and only if some point reaches it | the data `Ends`; log-normal | `recurrent_ends_lognormal_iff` | `RecurrentFrailtyNormalLimit`, with `RecurrentFrailtyGumbel` and `RecurrentFrailtyRegress` | nothing |
| Theorem 22 | No covariates, each cluster one event and one window from age 0 on a power law, ends not all the same and skewed to the left: a best answer | `Ends`; log-normal | `recurrent_skewed_best`, with `central_three` | `RecurrentFrailtySkew` | the size of `L - B` next to `B`; that the third central moment is `-2 zeta(3)` (that it is below 0 is proved) |
| Theorem 23 | The four suprema of the page, and a best answer if and only if some point reaches the larger of `P1 + N` and `P0 + Lambda` | `JointFrailty` with a log-normal frailty, every terminal event seen, from age 0, no covariates (`Joint`) | `recurrent_joint_iff` | `RecurrentFrailtyJointLimit`, with `RecurrentFrailtyMix` and `RecurrentFrailtyJoint` | nothing |
| Theorem 24 | Counts that spread more than Poisson counts about their regression on the ages: some point of the model is above `B`, and there is a best answer but for the case of the page | `Joint` | `recurrent_joint_above`, `recurrent_joint_best` | `RecurrentFrailtyJointBest`, `RecurrentFrailtyJointCounts` | (the size of `L - B` next to `B`) |
| After Theorem 24 | `E[z given y]` is strictly monotone, and with partial sums of one sign, not all 0, the slope is not 0. So what the package asks for is enough | `Joint` | `recurrent_joint_slope`, `recurrent_joint_counts` | `RecurrentFrailtyJointCounts` | nothing |
| Theorem 26 | For every `K` there are data without covariates with `K` peaks or more at variances above 0: `K` ranges of the variance, one after the other, each with a highest point inside and everything at its ends lower (`ManyPeaks`); for probabilities `K` compact sets apart from each other with everything on their edges lower (`ManyHills`) | the processes (`power` or not) with three laws; a baseline of jumps; `pooled_rate` for rates and for probabilities | `recurrent_many_peaks_process`, `recurrent_many_peaks_cox`, `recurrent_many_peaks_rates`, `recurrent_many_peaks_probabilities` | `RecurrentFrailtyManyPeaks`, `RecurrentFrailtyManyTrials`, with `RecurrentFrailtyManyLimit` and `RecurrentFrailtyMany` | ("uniformly": the limit is proved at each place, and concavity in the level does the rest) |
| Theorem 27 | Given Khovanskii's theorem, the likelihood has at most `1 + 3 (n + 3) (n + 13)^(2 G + 2) 2^((G + 1)(2 G + 1))` peaks, for `G` different exposures and at most `n` events in a cluster | counts in exposures, gamma frailty (`rateLik`); with or without events | `recurrent_peaks_ceiling`; its steps `countChain_chain`, `slopes_plane`, `strict_peaks_in_the_plane`, `strict_of_peak` | `RecurrentFrailtyPeakCount`, `RecurrentFrailtyChain`, with `RepairPfaff`, `RepairPfaffAges` and `RepairSard` | Khovanskii's theorem, which the page quotes: it is not proven, but a hypothesis with a name and its number (`KhovanskiiNumber`), for two equations in the plane. No code uses Theorem 27 |

**Tried against the package.** The log-likelihoods of the Lean definitions, each with the mean over the frailty taken
from the law itself by numerical integration, less those of the package, were the same constant at 4 or 5 points for
each set of random data: the shared model (three baselines, three laws, windows from age 0 and late, two items to a
cluster) to 1e-13; `RecurrentCoxFrailty` (Efron and Breslow, tied events, late entry, two laws) to 3e-14;
`pooled_rate` of both kinds to 6e-10 (the integration was cut there at a chance of about 1e-9).
`CauseSpecificFrailty` (a power law, a log-linear and a constant rate at once, two covariates,
from age 0 and late) to 2e-13. `SplineNHPP` (two knots, three laws, with and without covariates; 58 points) to 6e-14.
The nested model (two baselines, with and without covariates, from age 0 and late, either variance 0 or both above;
32 points, both factors integrated numerically) to 4e-14.
`JointFrailty` (log-normal, 24 points) to 5e-14.

**What was found.** Nothing on the page was wrong. For the second half of Theorem 12 five sources with 18 trials
in all are enough, and no limit is needed. For large variances Theorem 18 has two arguments on the page; the Lean
proof has one, as the two factors of an item can change places (`one_swap`).
The same step gives a bound for large variances of the clusters that is a little lower than the page's: `J(n, n, theta)` in
the place of `log Gamma(n) + log rho` (`ownJ_le`). Lemma 10 is proved from the closed form of one factor (`mass_next`),
without the beta variable. Theorem 23 is proved by letting the likelihood go on to the limits of the parameters, where
it is continuous: its highest value over all of them is reached (`value_highest`).
The package does not look at whether the coefficient of the covariate is 0, which Theorem 24 asks: with the partial sums
it asks for, it is not (`recurrent_joint_counts`). The page proves Lemma 5 for one process and Theorem 14 "as for
Theorem 2"; the Lean proof is one for both, and needs of each type only that some event of the same slope is before the
end. For Theorem 27 the Lean proof
needs no implicit function: with `u = m theta` the best level at a variance is `1 / theta = ratio u`, a formula, so the
likelihood along the best levels is seen to be analytic (`along_analytic`). Theorem 9 needs no slope of the integrated intensities, only that of the log-likelihood, and that is proved.
