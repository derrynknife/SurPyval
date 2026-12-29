# counts.rst in Lean, Theorems 16 to 31

Read: READY at 7c2b469b7

Counts seen through windows, `PromotionTime`, and the proportional odds of a DiscreteWeibull. Lemmas 1 to 5 and Theorems 1 to 15 are in `counts.md`.

A row `[s, b]` has a window `[e, d]`; `b` and `d` can be `⊤` (no end). `Row.Legal` asks for a weight above 0, for `[s, b]` in `[e, d]`, and that it is not all of it. A row without windows has `e = 0`, `d = ⊤`. "Best answer" is `Highest`: a member that no member is likelier than.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 16 | If every row starts at the first number of its window, or every row ends at the last one, there is no best NegativeBinomial. | any windows | `negBin_window_none` | `CountsWindowNegBin` | |
| Theorem 17 | Else there is one exactly if some member is at least as likely, in the same windows, as every edge law of (a) to (d), each under its own condition. | any windows | `negBin_window_best_iff` | `CountsWindowNegBinIff` | |
| Theorem 18 | The log-likelihood is `C - W`, both convex in `(log a, log q)`, and neither falls. | any windows; with every window shut also at `q ≥ 1` | `negBin_window_two_convex`, `negBin_shut_two_convex` | `CountsWindowCeiling` | |
| Theorem 19 (a) | Over a box it is at most the highest `C - Λ` at the corners, `Λ` any plane nowhere above `W`; on an edge with the corners of the far side. | any windows | `negBin_window_ceiling_plane`, `negBin_window_ceiling_edge_a`, `negBin_window_ceiling_edge_q` | `CountsWindowCeiling` | |
| Theorem 19 (b) | It is at most `C` at the far corner less `W` at the near one. | any windows | `negBin_window_ceiling_ends` | `CountsWindowCeiling` | |
| Theorem 19 (c) | It is at most the sum of `n log P(y ≤ b)` at the near corner over the rows that end. | any windows | `negBin_window_ceiling_low` | `CountsWindowCeiling` | |
| after Theorem 19 | Near `a = 0`, `q = 1`: the ceiling by the chance `w` to pass the first trial, and the closed form of the best `w`. | rows seen from the start in open windows; the other rows by themselves | `negBin_window_corner`, `corner_best_share` | `CountsWindowCover` | |
| Theorem 20 | If finitely many boxes cover, with ceilings at most `ℓ₀` at the edges and `ℓ₀ + δ` elsewhere, there is a best answer, and none is above `ℓ₀ + δ`. | any windows | `negBin_window_cover` | `CountsWindowCover` | |
| Theorem 21 | The log-likelihood is strictly concave in the page's numbers; so there is one peak at most, and one point of slope 0. | failures and running units, late entry too; `F₀` a Gamma, LogNormal, InverseGaussian or Rayleigh | `promotion_concave`, `promotion_one_peak`, `promotion_flat_best`, `promotion_four_one_peak` | `PromotionRows`, `PromotionBest` | (The climb, which is Lemma 2) |
| Theorem 22 | There is one highest point with `q = 0`; there is a best answer exactly if `s > 0`; else that point is above every member, and they come as near to it as one likes. | watched from new; failures at two ages, for the Rayleigh at one | `promotion_gamma_exists`, `promotion_lognormal_exists`, `promotion_inverse_gaussian_exists`, `promotion_rayleigh_exists` | `PromotionBest` | |
| Theorem 23 (a) | At each shape there is one highest point, a member exactly if `s(b) > 0`. | watched from new, one failure age is enough; `F₀` a Weibull | `promotion_weibull_shape` | `PromotionWeibull` | |
| Theorem 23 (b) | The two bounds on `P(b)`, and `P(b) → -∞` at both ends. | the same, failures at two ages | `promotion_weibull_bound_one`, `promotion_weibull_bound_two`, `promotion_weibull_ends` | `PromotionWeibullEnds` | |
| Theorem 23 (c), (d), (e) | There is a highest point over all shapes; if `s > 0` at the shape of the best Weibull there is a best answer; and when there is none. | the same | `promotion_weibull_highest`, `promotion_weibull_best`, `promotion_weibull_none` | `PromotionWeibullBest` | |
| Theorem 24 | The ceiling between two shapes, the cover, and the test that `s(b) < 0`. | the same | `promotion_weibull_chord`, `promotion_weibull_cover`, `promotion_weibull_edge_test` | `PromotionCeiling` | |
| Theorem 25 | With every failure at one age the log-likelihood has no upper limit. | failures and running units, late entry too; the eight families of the page | `promotion_one_age` | `PromotionOneAge` | |
| Theorem 26 | When there is no best BetaGeometric: (a), (b) and (c). | any windows | `betaGeo_window_none` | `CountsWindowBetaIff` | |
| Theorem 26a | Units all looked at once: a whole curve of best answers if `φ > v`, none if `φ ≤ v`. | one shut window, the two rows of the page | `betaGeo_looked_once` | `CountsWindowBetaOnce` | |
| Theorem 27 | There is a best BetaGeometric exactly if some member is at least as likely, in the same windows, as every edge law under which the data are possible. | any windows, some row with `s > e` | `betaGeo_window_best_iff` | `CountsWindowBetaIff` | |
| Theorem 28 (a) | On each square `log A`, `log g_j`, `log h_j` and `log M(s, t)` are convex and do not fall. | | `betaGeo_logs_convex` | `CountsBetaParts` | |
| Theorem 28 (b), (c) | So are `Ψ_j` and `G` where the page's `k_j` and `K` are large enough. | | `betaGeo_psi_convex`, `betaGeo_G_convex` | `CountsBetaParts` | |
| Theorem 28 (d) | In which directions `R(s, t)` and `A / h_j` rise, and at which corners they are highest. | | `betaGeo_pass_rises`, `betaGeo_square_rises`, `betaGeo_box_corners` | `CountsBetaParts` | |
| after Theorem 28 | `ℓ = C - W` with the weights of the page, whichever sets are written in the first way; both are convex and do not fall. | any windows | `ell_eq`, `betaGeo_two_parts`, `betaGeo_sides_convex` | `CountsBetaSplit`, `CountsBetaCeiling` | |
| Theorem 29 (a) | Over a box `ℓ` is at most the highest `C - Λ` at the corners; on an edge at those of the far side. | any windows; at `A = B = 0` no unit seen from the start in an open window | `betaGeo_ceiling_plane`, `betaGeo_ceiling_edge_u`, `betaGeo_ceiling_edge_v`, `tangent_below` | `CountsBetaCeiling` | |
| Theorem 29 (b) | It is at most `C` at the far corner less `W` at the near one, on an edge, on two or on none. | the same | `betaGeo_ceiling_ends` | `CountsBetaCeiling` | |
| Theorem 29 (c) | Near `A = B = 0`: `E log(1 + δ - w) + L log w` and the other rows. | any windows | `betaGeo_ceiling_corner` | `CountsBetaCover` | |
| Theorem 29 (d) | The cover. | any windows | `betaGeo_window_cover` | `CountsBetaCover` | |
| Theorem 30 | At a given baseline the log-likelihood is concave in the coefficients, strictly if the covariates of the rows that say something span the space. | any censoring, no windows | `odds_one_peak` | `CountsOdds` | |
| Theorem 31 | The page's four units have two local maxima, at the page's points and with its values. | the four units | `odds_two_peaks` | `CountsOddsTwo`, `IntervalJets` | |

How the statements are put:

* NegativeBinomial in windows: the page's `a = r q` and `q = 1 - p`. `winShare` has the page's sums `w_e(y)`, and `member_share` says that it is the chance under the law of `CountsDefinitions.lean`. A box is given by the ends of `a` and `q`, an edge is the end 0.
* BetaGeometric in windows: the parameters are `(α, β)`, the package's `a` and `b`. `betaLaw α β` is `betaGeo` of `CountsDefinitions.lean`; `beta_share` has the page's `ρ_j` and `μ`. In the squares a point has two coordinates from 0 to 1, whose logs are the page's `(u, v)`, and an edge is a coordinate 0.
* The edge laws of Theorems 17 and 27 are given by the chance of a row in its window (`geoShare`, `lateShare`, `earlyShare`, `cornerShare`, ...), as several of them are no laws of a count. For Theorem 27 (a) with `q < 1` `geoShare_eq` has the Geometric.
* Theorem 27 needs of "all other cases" only that some row has `s > e`. In the cases (b) and (c) of Theorem 26 both sides are false.
* Theorem 28 (b): on an edge the condition `A / h_j ≤ k_j` is asked for as `A ≤ k_j h_j`, which says the same where `h_j > 0`.
* Theorems 19 and 29: `Λ` is any plane that is nowhere above `W`. `tangent_below` says that a tangent plane of a convex function is one. Theorem 29 (a) at `A = B = 0`, where the plane is level both ways, is (b).
* Theorem 29 (c): "at most the highest over `w`" is said with a `w` between 0 and 1, the member's own; `corner_best_share` has the highest value. A row entered at 1 that is then all of its window is left out of the later rows.
* Theorem 24 (b): finitely many intervals are not asked for.
* Theorem 25: with late entry too, as on the page.

Proofs that are not the page's:

* Theorem 20 and Theorem 29 (d) go directly: outside a closed and bounded set of members none is likelier than the one in hand. Theorems 17 and 27 are not used.
* Theorem 22: in one go for all four families, from the behaviour of a log-concave likelihood along rays (`PromotionHazard.lean`), with Fatou's lemma as on the page.
* Theorem 26a: the member with `p > φ` is one with `β = 1` and `α` large, in place of the limits as `β → 0`.
* Theorem 28 (b) and (c): `F(P - S) + K S` lies above `μ P + (K - μ) S` and a number, `μ` the slope of `F` at the point, and touches it there. No second derivatives.
* Theorem 31: the kernel of Lean computes the intervals, with whole numbers over `2^80` and each step rounded outward (`IntervalJets.lean`, whose `jet_sound` is proved); the cube has sides of `2 · 10^-9`, and `m = 10^-3`. Nothing is taken over from the page's program but the two points and guesses of the logs, which the kernel checks.

Tried against the package, the greatest difference of the log-likelihoods over 1 plus its size: `sp.BetaGeometric` in windows of every kind at 177 random parameters (2e-15), `sp.NegativeBinomial` at 180 (7e-12), `sp.PromotionTime` of the nine families of `PromotionFour.lean`, `PromotionWeibull.lean` and `PromotionOneAge.lean` at some 340 (5e-15), and `sp.PO(sp.DiscreteWeibull)` at the fit to 30 samples (3.0e-15), whose coefficients have the other sign than the page's: a positive one lengthens life.

Lemmas that other pages could use: `IntervalJets.lean` (values, slopes and second derivatives of an expression of three variables, enclosed over a box by the kernel) with `peak_inside` of `CountsOddsTwo.lean`; `CountsConvexLogs.lean` (sums and products of functions with a convex log, Hölder); `bent_convex`, `two_logs` and `tangent_below`; `best_of_cover`; `PromotionHazard.lean` (a hazard whose log is linear in the parameters).

Found wrong on the page: nothing. That `sp.PO` gives the page's coefficients with the other sign is now said there.
