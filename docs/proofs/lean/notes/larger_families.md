# larger_families.rst

Work in progress: what is not in the table is not in Lean yet.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Fact 1 | The integral over one variable of a function that is log-concave in all of them is log-concave in the others. | none | `families_prekopa`, `families_prekopa_line` | `LargerFamiliesPrekopa` | That it is strict where the density is; more than one variable of integration (the page needs one). |
| Fact 3 | A log-concave density with the highest value `M` is, further than `D > 2 / M` from its place, at most `M e^{-D M / 2}`, and the chance beyond at most `2 e^{-D M / 2}`. | none | `families_fall_right`, `families_fall_left` | `LargerFamiliesDensity` | Densities that are 0 somewhere (no member of the page's families is). |
| Lemma 2 | A concave function in the plane is nowhere above the best of its values at three points about its top by more than `r² (1 + η)`. | none | `families_three_points` | `LargerFamiliesCeilings` | |
| Lemma 3 | Between two shapes the best log-likelihood is at most `C` plus the lower of two lines, which is highest at an end or where the lines cross. | none | `families_between_shapes`, `families_highest_of_lines` | `LargerFamiliesCeilings` | That the best log-likelihood over the place and the spread is `C` plus a concave function of the shape (from Theorems 4 and 8). |
| Theorem 2 | If one age explains every row there is no best answer, but where every finite end is that age and there are units found failed and units still running: then the laws with the right share of failures by that age are the best, one at every spread. | every kind of row, any weights | `families_no_best_of_one_age`, `families_best_of_one_age`, `families_curve_of_one_age`, `families_no_best_of_one_kind` | `LargerFamiliesOneAge` | Shown of any set of laws that is closed under moving and stretching the log age; that the GeneralizedGamma (every `Q`) and the ExpoWeibull are such sets is `gg_laws` and `ew_laws` (`LargerFamiliesLaws`). The GeneralizedF is not shown yet. |
| Theorem 3, first half | With units found failed and units still running only, and no age that explains them all: if the mean age of those found failed is not above that of those running there is no best answer. Every law is below `V`, and some come as near to it as one likes. | units found failed and still running, any weights | `families_no_best_one_sided`, `families_below_level`, `families_near_level` | `LargerFamiliesOneSided` | The second half (that Theorem 1 holds where the mean is above). For the GeneralizedGamma (every `Q`) and the ExpoWeibull by `gg_logConcave` and `ew_logConcave`; the GeneralizedF is not shown yet. |
| Theorem 4 | The log-likelihood of the GeneralizedGamma is `N c(k)` plus a jointly concave function of the shape, the spread and the place, and `c` is convex. | every kind of row, any weights | `ggamma_jointly_concave`, `ggamma_constant_convex` | `LargerFamiliesGamma` | The formula `c'' = 1 / k - ψ'(k + 1)`. |
| Lemma 6 | The highest value over `w` of the GeneralizedGamma's log density less `m w` is `c_w(Q) + m² g(m Q)`, and with `m` held its part in `g` bends by `m⁴ g''(m Q)`, `g'' ≤ max(1, (1 - m Q)^{-2}) / 6`. | none | `ggamma_tilted_highest`, `ggamma_tilted_bend` | `LargerFamiliesTilt` | The series of `g` (its integral is what is used), and that of `c_w''` in the sum. |
| The ExpoWeibull's density | It is strictly log-concave: `V ≥ (1 + min(μ, 1)) v / 2 > 0`. | none | `expoweibull_bend_ge` | `LargerFamiliesExpoWeibull` | |
| Theorem 8 | The log-likelihood of the ExpoWeibull is `N (μ log μ - μ)` plus a jointly concave function of the shape, the spread and the place. | every kind of row, any weights | `expow_jointly_concave` | `LargerFamiliesExpoShape` | |

The densities `ggamma` and `expow` are the package's, of the log of the age. They were compared with `GeneralizedGamma.log_df` and
`ExpoWeibull.log_df` (plus the log of the age) at 500 random members and ages: the same to 5e-14 of their size.

Nothing was found wrong on the page so far.

The convexity of `c` and of `μ log μ - μ` needs no digamma function: a density has the integral 1, so `C` is minus the log of an
integral that Fact 1 says is log-concave.
