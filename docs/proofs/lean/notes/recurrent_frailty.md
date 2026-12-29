# recurrent_frailty.rst in Lean

Read: READY at 104852067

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
| Theorem 6 | At a given variance no other point is flat, or as good, as the best | shared, causes; three laws | `recurrent_strictly_concave`, `recurrent_one_peak` | `RecurrentFrailtyConcave` | (that there is a best one is `recurrent_best_bounded` with one law) |
| Lemma 6 | `ψ` and `J` of the gamma in closed form, the slope of `J`, and which way its parts go | gamma | `recurrent_gamma_adds`, `recurrent_gamma_J`, `recurrent_gamma_J_slope`, `recurrent_gamma_J_parts` | `RecurrentFrailtyUnbounded`, `RecurrentFrailtyJ` | the slope at `θ = 0` itself: its formula is `gammaJ'_zero`, but that it is the one-sided slope there is not said |
| Theorem 9, first form | One ceiling for every variance, from points whose slopes cancel | shared, causes; three laws | `recurrent_ceiling` | `RecurrentFrailtyCeiling` | that `L` has a slope at the points is a hypothesis; every cluster has a window |
| Theorem 9, second form | The ceiling that is a plane in the variance too | shared, causes; log-normal, inverse Gaussian | `recurrent_ceiling_plane`, `recurrent_jointly_concave` | `RecurrentFrailtySpread` | as above, with the slope in the parameters and the variance together |
| Theorem 10 | A best answer if and only if some source had an event | `pooled_rate`, rates | `recurrent_rates_iff` | `RecurrentFrailtyFinite` | nothing |
| Theorem 11 | A best answer if and only if some source had both, or every source had one trial | `pooled_rate`, probabilities | `recurrent_probabilities_iff` | `RecurrentFrailtyPooled` | nothing |
| Theorem 12, first half | At a given `θ` one mean is flat, and it is the best | probabilities | `recurrent_probabilities_one_peak` | `RecurrentFrailtyPooledCeiling` | the two peaks over both |
| Theorem 13 | The ceiling from one mean | probabilities | `recurrent_probabilities_ceiling` | `RecurrentFrailtyPooledCeiling` | nothing |
| Theorem 14 | The same as Theorem 2, with types of event | causes; gamma, log-normal | `recurrent_causes_best` | `RecurrentFrailtyBest` | nothing |
| Theorem 15 | A best answer if and only if there is no direction | `RecurrentCoxFrailty`; gamma, log-normal | `recurrent_cox_gamma_iff`, `recurrent_cox_lognormal_iff` | `RecurrentFrailtyFinite` | that the condition is that of `AndersenGill` |

Not done yet: Theorems 4, 5, 7, 8, 12 (second half), 16 to 27, and Lemmas 7 to 10.

**Tried against the package.** The log-likelihoods of the Lean definitions, each with the mean over the frailty taken
from the law itself by numerical integration, less those of the package, were the same constant at 4 or 5 points for
each set of random data: the shared model (three baselines, three laws, windows from age 0 and late, two items to a
cluster) to 1e-13; `RecurrentCoxFrailty` (Efron and Breslow, tied events, late entry, two laws) to 3e-14;
`pooled_rate` of both kinds to 6e-10 (the integration was cut there at a chance of about 1e-9).
`CauseSpecificFrailty` has not been tried.

**What was found.** Nothing on the page was wrong. The page proves Lemma 5 for one process and Theorem 14 "as for
Theorem 2"; the Lean proof is one for both, and needs of each type only that some event of the same slope is before the
end. Theorem 9 needs no slope of the integrated intensities, only that of the log-likelihood.
