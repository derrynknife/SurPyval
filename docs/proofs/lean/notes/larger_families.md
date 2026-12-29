# larger_families.rst

Work in progress: what is not in the table is not in Lean yet.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Fact 1 | The integral over one variable of a function that is log-concave in all of them is log-concave in the others. | none | `families_prekopa`, `families_prekopa_line` | `LargerFamiliesPrekopa` | That it is strict where the density is; more than one variable of integration (the page needs one). |
| Fact 3 | A log-concave density with the highest value `M` is, further than `D > 2 / M` from its place, at most `M e^{-D M / 2}`, and the chance beyond at most `2 e^{-D M / 2}`. | none | `families_fall_right`, `families_fall_left` | `LargerFamiliesDensity` | Densities that are 0 somewhere (no member of the page's families is). |
| Lemma 1 | At fixed shapes the log-likelihood is concave in the spread and the place, and strictly where the rows have two different finite ends or a failure at a known age. | every kind of row, any weights | `families_place_concave`, `gg_place_concave`, `ew_place_concave` | `LargerFamiliesPlace` | The GeneralizedF. |
| Lemma 2 | A concave function in the plane is nowhere above the best of its values at three points about its top by more than `r² (1 + η)`. | none | `families_three_points` | `LargerFamiliesCeilings` | |
| Lemma 3 | Between two shapes no member is above `C` plus the lower of two lines, each from a bound on all members at one shape and one member at another; and that is highest at an end or where the lines cross. | every kind of row, any weights | `families_between_shapes`, `families_highest_of_lines`; with members `families_cell`, `families_cell_at_zero`, `gg_rest_concave`, `ew_rest_concave` | `LargerFamiliesCeilings`, `LargerFamiliesShapes` | The same with the `C` of Theorem 9 (that theorem is not in yet). |
| Fact 2 | If densities tend to a density and the laws of members with them, moved and stretched, converge to a law that is no single point, that law has the limit density, moved and stretched. | none | `families_types` | `LargerFamiliesTypes` | Said of log-concave densities that converge, not of any laws (the page uses no more). |
| Limit laws of the GeneralizedGamma | They are power laws that stop at an age and Pareto laws that begin at one, and members come near their log-likelihood. | every kind of row | `gg_limit_laws`, `powerLaw_near`, `logLik_tendsto` | `LargerFamiliesGammaLimits` | That each of these laws is a limit law (members do converge to it: `powerLaw_near`), written as one theorem. |
| Limit laws of the ExpoWeibull | They are power laws that stop at an age and Frechet laws, and members come near their log-likelihood. | every kind of row | `ew_limit_laws`, `ew_power_near`, `ew_frechet_near` | `LargerFamiliesExpoLimits` | The same. |
| Theorem 1 | If no age explains every row and some row is a failure at a known age or an interval, there is a best answer exactly when some member is at least as likely as the best limit law. | every kind of row, any weights | `gg_best_iff`, `ew_best_iff`; for any family `families_best_iff`, `families_best_iff_limits` | `LargerFamiliesGammaLimits`, `LargerFamiliesExpoLimits`, `LargerFamiliesLimits` | The GeneralizedF. For the other two nothing: the limit laws are written out in the theorem. |
| Theorem 2 | If one age explains every row there is no best answer, but where every finite end is that age and there are units found failed and units still running: then the laws with the right share of failures by that age are the best, one at every spread. | every kind of row, any weights | `families_no_best_of_one_age`, `families_best_of_one_age`, `families_curve_of_one_age`, `families_no_best_of_one_kind` | `LargerFamiliesOneAge` | Shown of any set of laws that is closed under moving and stretching the log age; that the GeneralizedGamma (every `Q`) and the ExpoWeibull are such sets is `gg_laws` and `ew_laws` (`LargerFamiliesLaws`). The GeneralizedF is not shown yet. |
| Theorem 3 | With units found failed and units still running only, and no age that explains them all: if the mean age of those found failed is not above that of those running there is no best answer, every law being below `V` and some as near to it as one likes; and in any case there is one exactly when some member is at least as likely as `V` and as every limit law. | units found failed and still running, any weights | `families_no_best_one_sided`, `families_below_level`, `families_near_level`; `families_best_iff_one_sided`, `gg_best_one_sided`, `ew_best_one_sided` | `LargerFamiliesOneSided`, `LargerFamiliesMeans` | The GeneralizedF. |
| Theorem 4 | The log-likelihood of the GeneralizedGamma is `N c(k)` plus a jointly concave function of the shape, the spread and the place, and `c` is convex. | every kind of row, any weights | `ggamma_jointly_concave`, `ggamma_constant_convex` | `LargerFamiliesGamma` | The formula `c'' = 1 / k - ψ'(k + 1)`. |
| Lemma 5 | The log of the highest density of the GeneralizedGamma's `w` has a second derivative in `Q` of at most `-1/6 + Q⁴ / 12`. | none | `ggamma_top_bend` (with `log_gamma_rest`, Stirling's formula with its rest) | `LargerFamiliesStirling` | The value at `Q = 0` itself (the formula divides by `Q`). It is shown for all other `Q` up to 1 in size, where the page has 1/4. |
| Lemma 6 | The highest value over `w` of the GeneralizedGamma's log density less `m w` is `c_w(Q) + m² g(m Q)`, and with `m` held its part in `g` bends by `m⁴ g''(m Q)`, `g'' ≤ max(1, (1 - m Q)^{-2}) / 6`. | none | `ggamma_tilted_highest`, `ggamma_tilted_bend` | `LargerFamiliesTilt` | The series of `g` (its integral is what is used), and that of `c_w''` in the sum. |
| The ExpoWeibull's density | It is strictly log-concave: `V ≥ (1 + min(μ, 1)) v / 2 > 0`. | none | `expoweibull_bend_ge` | `LargerFamiliesExpoWeibull` | |
| Theorem 8 | The log-likelihood of the ExpoWeibull is `N (μ log μ - μ)` plus a jointly concave function of the shape, the spread and the place. | every kind of row, any weights | `expow_jointly_concave` | `LargerFamiliesExpoShape` | |

The densities `ggamma` and `expow` are the package's, of the log of the age. They were compared with `GeneralizedGamma.log_df` and
`ExpoWeibull.log_df` (plus the log of the age) at 500 random members and ages: the same to 5e-14 of their size.

A limit law (`IsLimitLaw`) is a probability law that a sequence of members converges to, that is no member and no single point. Its
density at an age is the least upper bound of what the chances of ever shorter stretches next to the age come to over their
lengths (`higher`): at a jump the higher side, and at a member its density (`limLogLik_member`).

The page says of the limit laws "the highest log-likelihood"; where the data are impossible under such a law its log-likelihood is minus
infinity. Lean's log of 0 is 0, so the theorems speak of the laws under which the data are possible (`PossibleD`).

Found on the page: Theorem 7 (and so 12) needs that the slope `λ_T` at the last failure is below 1. The page had it follow from the law's
best place to stop, which is so only where no range ends at that age. The page is put right; the code asked for it already.

The convexity of `c` and of `μ log μ - μ` needs no digamma function: a density has the integral 1, so `C` is minus the log of an
integral that Fact 1 says is log-concave.
