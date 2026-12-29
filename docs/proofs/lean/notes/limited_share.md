# limited_share.rst in Lean

Read: READY at 7c2b469b7

*A Limited Share That Can Fail* (`lfp=True`). Every lemma and theorem of the page is proven, with weights above 0. Theorem 8 supposes nothing any more: what the Gamma and the Beta do on the ways out is Theorem 2 of `gamma_beta_gompertz.rst` (`gamma_ways_out`, `beta_ways_out`).
A member has `0 < p ≤ 1`. The seven families of Theorems 1, 2 and 9 are those of `FirstPageMembers.lean` (Weibull, LogNormal, LogLogistic, Normal, Logistic, Gumbel, GumbelLEV), through the law of the line at `b y - a`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| The likelihood | In the family's own parameters it is `n_F log p + C + Σ n log(1 - p Φ(b c - a))` less a number that no parameter changes. | all rows of the page, the seven families | `share_lik_eq` | `LimitedShareRows` | – |
| Theorem 1 | With an exact failure there is a highest point exactly if no one time explains every failed row; with a range that has two finite ends there is one if no one time does. | all rows of the page, the seven families | `limited_share_best_iff`, `limited_share_exists` (in `(p, a, b)`: `limited_exists`, `limited_none`) | `LimitedShareRows` | – |
| Theorem 2 | Without an exact failure there is a highest point exactly if some member is as high as the best step. | rows without an exact failure | `limited_share_step_iff` (in `(p, a, b)`: `limited_step_iff`) | `LimitedShareSteps` | – |
| Lemma 1 | `S = -∞` if some failed row starts after the earliest end `e_m`; otherwise the best step at `e_m` has the value `S`. | rows without an exact failure | `limited_share_no_step`, `limited_share_step_at` | `LimitedShareBest` | – |
| The likelihood of a step at `e_m` | It is `v^A (w - v)^B w^D (1 - v)^E (1 - w)^H`, and its log is concave. | the same | `limited_share_step_value`, `limited_share_step_concave` | `LimitedShareBest` | The formulas by which the code finds `v` and `w` |
| Theorem 3 | Exponential, Rayleigh: there is a highest point if some failed row is an exact failure or a range that starts after age 0, and none without a failed row, or without a running one where every failed row is a range from age 0. | all rows of the page | `limited_share_one_exists`, `limited_share_one_none` | `LimitedShareOneNumber` | – |
| Theorem 4 | Exponential, Rayleigh, units looked at once: 1, 2 and 3 of the page. | failed from age 0, or running | `limited_share_look_iff`, `limited_share_look_young`, `limited_share_look_falling`, `oneLik_looked` | `LimitedShareLooked` | – |
| The table of families | The Normal, LogNormal, Gamma, Beta, InverseGaussian, Exponential and Rayleigh have the density `k(x) e^(θ · T(x) - A(θ))`; their own parameters are one-to-one with `θ`, and continuous both ways. | – | `limited_share_normal`, `limited_share_lognormal`, `limited_share_gamma`, `limited_share_beta`, `limited_share_inverse_gaussian`, `limited_share_exponential`, `limited_share_rayleigh` | `LimitedShareFamilies`, `LimitedShareFamiliesMore` | "Smooth" is proven as "continuous", which is what the peaks need |
| Lemma 2 | `B_c` and `A` are strictly convex. | – | `limited_share_convex` | `LimitedShareOnePeak` | – |
| Theorem 5 | With an exact failure and a running unit a peak is above every other member, and so is a member at which the slopes are as the page says. | exact failures and running units | `limited_share_only_peak`, `limited_share_peak_flat`; in the family's own parameters `limited_share_own_peak` | `LimitedShareOnePeak`, `LimitedShareOwn` | – |
| "With no running row" | A share below 1 is worse than `p = 1`, and there the log-likelihood is strictly concave in `θ`. | exact failures | `limited_share_none_running` | `LimitedShareOwn` | – |
| Theorem 6 | No member is more than `Δ + (n_F - W) abs φ₁ + abs(s (φ₁ - φ₀))` above the numbers of a search. | exact failures and running units | `limited_share_gap` | `LimitedShareGap` | (`Δ` is a hypothesis, as on the page; the rounding) |
| Theorem 7 | The bound on a triangle of `(a, b)`. | all rows of the page | `limited_share_triangle` | `LimitedShareGap` | – |
| Theorem 8 | Gamma, Beta: as Theorem 1. | all rows of the page, and for the Beta ranges that end at 1 | `limited_share_gamma_best`, `limited_share_beta_best`; on the way `gamma_all_ways_out`, `beta_ways_out`, `limited_share_gamma_iff`, `limited_share_gamma_exists`, `limited_share_beta_iff`, `limited_share_beta_exists` | `LimitedShareSolved`, `GammaBetaGompertzBetaWays`, `LimitedShareGather`, `LimitedShareGammaBeta` | |
| Theorem 9 | No member is as high as the best of all masses with three ends or more; with two and with one, exactly when the page says so. | rows without an exact failure | `limited_share_three`, `limited_share_two`, `limited_share_one` | `LimitedShareLevel` | – |
| "How the code knows that no choice is above `S`" | None is, if no slope is above the weight of all rows, and only then. | rows without an exact failure | `limited_share_no_law`, `limited_share_moved` | `LimitedShareAnyLaw` | The rounding |

**Read exactly.** In Theorem 3, "there is no failed row" has to mean that some row is left: with no rows at all the log-likelihood is 0 everywhere, and every member is a highest point. In Theorem 2 of `gamma_beta_gompertz.rst` (`WaysOut`) "leaves every closed and bounded set of parameters" is said as: outside some closed and bounded set of parameters `C` is below any given number.

**Proofs that are not the page's.** The second half of Theorem 8: that a Gamma or a Beta can gather at `t` with half failed by `t` comes from the mean and the variance (Chebyshev's inequality) and from the density having one hill, and not from the log-concavity of the chance. That the InverseGaussian's density has the total 1 is proven from its chance, `Φ(u) + e^(2 λ / μ) Φ(v)`.

**What no theorem says.** The page's own list, and: that a fit covers the plane with triangles, that the log-likelihood is concave next to the fit where the code says so, and every allowance for rounding. A fit that is "verified" by triangles is argued on the page and not proven.

**Tried against the package.** The log-likelihood as the Lean files define it, in each family's own parameters, against `neg_ll()` of fits with `lfp=True`: 410 random samples of 4 to 10 rows (exact, running, found failed, ranges; weights 1 to 4) of the twelve families: at most 1.3e-14 of the value apart. `S`, as the highest over all ends and all `0 ≤ v ≤ w ≤ 1`, against the
package's `one_step`: 122 random samples, at most 3e-16 apart, and on 25 more both have no step.

**Found wrong on the page:** nothing, but for the words "some row is left" in Theorem 3.

**The ways out of a Beta** (`GammaBetaGompertzBetaWays.lean`) are not the page's proof: the chance on the far side of an age comes from the mean of a power of the age, with an exponent that grows with `a + b`, and the density at an age from the chance of a short range around it.
