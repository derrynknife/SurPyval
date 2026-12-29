# counts.rst in Lean, Lemmas 1 to 5 and Theorems 1 to 15

Theorems 15a, 15b and 15c are in work.

The rows, the laws and the likelihood are in `CountsDefinitions.lean`; the stages of the Hypoexponential, for which the page's rows are other ones, in `CountsStages.lean` and `CountsStagesExist.lean`. Theorems 16 to 31 have a note of their own.

"Any rows" are counts seen exactly, units found failed, units still running and counts in a range, without windows, with any weights above 0. A row `[s, b]` *ends* if `b` is finite and *starts late* if `s ≥ 1`. The likelihood is a product of powers, so that it is 0, and not an error, where a row is impossible.
"Best answer" is `Highest`: a member of the family that no member is likelier than. "No other top" is said of a point with a neighbourhood in which nothing is higher.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | There is a best answer exactly if some member is at least as likely as every edge law. | any function on any set of parameters; laws of a count | `edges_best_iff`, `law_edges_best_iff` | `CountsEdges`, `CountsNegBinExists` | |
| Lemma 2 | A climb that starts above the edges gathers only where the slope is 0, and converges if there is one such point as high as the start. | any function with a continuous slope | `climb_gathers`, `climb_converges` | `CountsEdges` | |
| Lemma 3 | Given that a count is in a range its variance is at most what it was, where `f(y + 1) / f(y)` does not rise; and less where it falls strictly and the range leaves something out. | any masses on whole numbers with a finite variance | `var_le`, `var_lt` | `CountsVariances` | |
| Theorem 1 (a) | If no row starts late, the mean 0, or `p = 1`, makes the data certain, and nothing else does. | any rows | `poisson_all_zero`, `geometric_all_zero` | `CountsPoissonGeometric` | |
| Theorem 1 (b) | If no row ends there is no best answer. | any rows | `poisson_none`, `geometric_none` | `CountsPoissonGeometric` | |
| Theorem 1 (c) | Else there is exactly one, inside the range; only there the slope is 0; no other top. | any rows | `poisson_one_best`, `geometric_one_best` | `CountsPoissonGeometric` | |
| after Theorem 1 | The best mean of a Poisson is that of the counts; the best `p` of a Geometric is failures over failures and trials survived. | counts seen exactly; for the Geometric units still running too | `poisson_mean`, `geometric_share` | `CountsPoissonGeometric` | The ceiling for other rows (Theorems 5 and 6 of the first page). |
| Theorem 2 | With flat data at two counts or more no NegativeBinomial and no BetaGeometric is best; at one count a whole curve is. | units found failed or still running, both kinds | `flat_negBin_none`, `flat_betaGeo_none`, `one_cut_negBin`, `one_cut_betaGeo` | `CountsFlat` | |
| Theorem 3 (a) | If no row starts late, or no row ends, there is no best NegativeBinomial. | any rows | `negBin_none_certain` | `CountsNegBinExists` | |
| Theorem 3 (b) | Else there is one exactly if some member is at least as likely as every Poisson and, where no row both starts late and ends, as every `N_w`. | any rows | `negBin_best_iff` | `CountsNegBinExists` | |
| Theorem 4 | There is a best NegativeBinomial exactly if the variance is above the mean. | counts seen exactly | `negBin_seen_iff` | `CountsNegBinSeen` | |
| Theorem 5 | At a given `r` the log-likelihood is strictly concave in `log(q / p)`, with one highest point, one point of slope 0, and no other top. | any rows, one that ends and one that starts late | `negBin_concave_at_size`, `negBin_one_best_at_size` | `CountsPoisson` | |
| Theorem 5a | Under the page's hypothesis on the mean and the excess there is exactly one point at which both slopes are 0, the best answer, and no other top. | counts seen exactly, variance above the mean | `negBin_one_peak`, `covered_of_half` | `CountsNegBinOnePeak` | |
| Theorem 6 (a) | Without late entry there is no best BetaGeometric if no row ends, or if none starts late. | any rows | `betaGeo_none_certain` | `CountsBetaExists` | |
| Theorem 6 (b) | There is one exactly if some member is at least as likely as every Geometric and, where no row that ends has `s ≥ 1`, as every `N_w`. | any rows with late entry, one that ends, and one from the start that passed its first trial | `betaGeo_best_iff` | `CountsBetaExists` | The Geometric with `p = 1` and `N_0`, `N_1`, under which the data are impossible. |
| Theorem 7 | There is a best BetaGeometric if the variance is above `m (m + 1)`. | counts seen exactly, not all 0 | `betaGeo_seen` | `CountsBetaExists` | |
| Theorem 8 | At a given `theta` the log-likelihood is strictly concave in `pi`, with one highest point and no other top. | as in Theorem 6 (b) | `betaGeo_concave_at_theta`, `betaGeo_one_best_at_theta` | `CountsBetaPeak` | |
| Theorem 9 | There is a best law with `k + 1` stages exactly if some such law is at least as likely as every law with `k`. | failures at known ages and in ranges, units still running; one that failed | `stages_best_iff` | `CountsStagesExist` | |
| Theorem 10 | With two stages there is always a best law. | failures at known ages and units still running, at least one a failure | `two_stages_best` | `CountsTwoStagesBest` | |
| the formulas for two stages | The page's density and chance to outlive, with the rates `u (1 + c)` and `u (1 - c)`. | | `two_failBy`, `two_density` | `CountsTwoStages` | |
| Theorem 11 | At a given `c` the log-likelihood is strictly concave in `log u`, with one highest point and no other top. | as in Theorem 9, and some row that does not allow a failure right after age 0 | `two_stages_concave`, `two_stages_one_best` | `CountsTwoStagesPeak` | |
| Theorem 12 | Two equal stages are a point of slope 0; a peak if the variance is below half the square of the mean, and not a top if above; and seven failures at 1 with eleven at 11 have two peaks. | failures at known ages | `equal_stages_flat`, `equal_stages_peak`, `equal_stages_no_peak`, `two_peaks` | `CountsTwoPeaks` | The two log-likelihoods of the example, -55.29 and -53.31. |
| Theorem 13 | The likelihood for a life rounded up is that of the life itself with each count read as a range. | any rows, in any windows | `rounded_share`, `rounded_lik` | `CountsRounded` | |
| Theorem 14 | `Discretize(Rayleigh)` has a best answer exactly if some row ends and some starts late; it is the only one, and the only point of slope 0. | any rows | `rounded_rayleigh_best_iff`, `rounded_rayleigh_one_best` | `CountsRounded` | |
| Theorem 15 | If the second derivative in `x` is at least `-K`, the highest over `s` is at most its chord and `K w² λ (1 - λ) / 2`, which has the page's highest point. | any function | `below_chord`, `chord_ceiling` | `CountsChord` | |
| Lemma 4 | A concave function is at most its value at `s₀` and its slope there times the way to a point where the slope has the other sign. | any concave function | `best_from_above` | `CountsChord` | |
| Lemma 5 | The log of a sum or an integral bends by at least the weighted mean of what the logs of its parts do. | any positive functions; for the integral, where slopes may be taken under it | `log_sum_bend`, `log_integral_bend` | `CountsChord` | |

Not numbered on the page, and not in Lean:

* the paragraphs *Convergence*, which are Lemma 2 with the theorem before;
* *How many peaks, over both*: open, or cited (Anscombe's conjecture).

How the statements are put:

* Theorem 6 (b) and Theorem 8 have rows with a late entry; all others up to 14 but Theorem 13 are for rows without windows, as on the page.
* A BetaGeometric is given by the page's `pi = a / (a + b)` and `theta = 1 / (a + b)`. `betaGeo_eq_beta` has its usual form.
* In Theorem 9 the page asks also that some row does not allow a failure right after age 0. It is not needed: without it neither side of "if and only if" holds.
* A stage is given by its rate, and in the proofs by its mean, for which 0 is allowed: such a stage takes no time. The density is the slope of the chance to have failed (`failBy_deriv`).

Proofs that are not the page's:

* Theorems 1 and 5: the slope of the log of the chance of a range has only its two ends in it, and falls; no variances and no theorem of Prékopa.
* Theorem 4: the slope of the log-likelihood in `r` is compared at `r` and at `r + 1`, without integrals.
* Theorem 5a: one step with the kernel `∑ 1 / (r + t + n) ^ 3`, which is strictly log-convex, where the page has two steps with `exp (- r u)`. The function `K` is the page's.
* Theorem 9: the likelihood is continuous on all means that are not below 0, and goes to 0 where one grows without limit.
* Theorem 11: by `GeneralLogConcave.lean`, without Prékopa.

Tried against the package: the likelihood of `CountsDefinitions.lean` and that of `sp.NegativeBinomial`, `sp.BetaGeometric` and `sp.Geometric` on 120 random samples with rows and windows of every kind (greatest difference of the log-likelihoods 7e-12); the density and the chance to outlive of two stages on 200 pairs of rates, a tenth of them equal (4e-15), and
that of three stages by the time the first takes (9e-16); the masses of `Discretize(Rayleigh)` on 200 (6e-15).

Lemmas that other pages could use: `CountsChord.lean` (the chord, for any `L(x, s)`), `CountsKernel.lean` (one change of sign through a log-convex kernel), `CountsStages.lean` (sums of Exponentials with any means).

Found wrong on the page: nothing.
