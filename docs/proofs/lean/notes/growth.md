# growth.rst

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| The data and the scale | The log-likelihood, `P`, the rates of the seven models in their own parameters. | - | `growthLik`, `profile`, `growth_models`, `rate_span`, `profile_eq` | `GrowthRates`, `GrowthSpans`, `GrowthOne` | the `EffortClock` (below) |
| Theorem 1 | The best scale is `N / G` and the only one, and the log-likelihood at any other. | any events, any stretches, any rate | `growth_scale`, `growth_best_scale`, `growth_profile_scale` | `GrowthRates` | |
| Lemma 1 | The log of an integral of `e^(s z)` has the mean of `z` for its slope and the variance for the second; it is convex, strictly if `z` is not constant; far out the slope goes to the greatest `z`. | any measure | `growth_log_slopes`, `growth_log_convex`, `growth_mean_far` | `GrowthMeans` | |
| Lemma 2 | `-log(1 + s t)` and `-log(s + t)` are convex in `s`; the log of an integral of rates with a convex log is convex. | any measure | `growth_hyperbola_convex`, `growth_integral_log_convex` | `GrowthCeiling` | |
| Lemma 3 | A log-concave law that is cut has at most the variance it had, and less in the cases of the page. | - | `growth_cut_variance` with `Bow.cut_top`, `Bow.cut_bottom`; for the models `vr_shorter`, `vr_width` | `GrowthCut`, `GrowthShorter`, `GrowthStretches` | |
| Theorem 2 | When there is a best fit, that it is the only peak, and that a climb goes to it. | failures at known times, any stretches, weights | `growth_exact_defects`, `growth_exact_power`, `growth_exact_cox`, `growth_exact_one_system` | `GrowthExact` | |
| Theorem 3 | The same for counts; one stretch for all, different stretches, and a power law with everything from 0. | counts and failures at known times | `growth_counted_same`, `growth_counted_all`, `growth_counted_different`, `growth_power_from0`, `growth_from0_best`, `growth_from0_none` | `GrowthCounted`, `GrowthStretches` | |
| Theorem 4 | For each of the seven models there are data with two best curves. | the page's | `goel_two_best`, `cox_two_best`, `rayleigh_two_best`, `power_two_best`, `yamada_two_best`, `musa_two_best` | `GrowthTwo` | |
| Lemma 6 | A sum of terms `p(s) e^(λ s)` has fewer zeros than `Σ (degree + 1)`. | - | `growth_exponential_zeros` | `GrowthZeros` | |
| Theorem 4a | `P` is constant, or has no more places with the slope 0, and no more peaks, than the page says. | any events, any stretches | `growth_most_peaks`, `growth_most_peaks_plain`, `growth_most_peaks_yamada` | `GrowthPeaks` | the remark on Khovanskii's theorem |
| Theorem 5 | There is a best fit exactly if some curve has a `P` at least as high as both limits, and the list of the limits. | any events, any stretches | `best_iff_limits`, `growth_best_iff_limits`; `far_falls`, `far_counted`, `far_exact`; `near_late`, `near_from0`, `near_counted`, `cox_low_falls`, `cox_low_counted`, `cox_low_exact`; `musa_best_iff_limits`, `musa_near`, `musa_far_late`, `musa_far_from0`, `musa_far_counted`; the remarks after it: `growth_exists_enough`, `musa_exists_enough`, `musa_later_mean` | `GrowthLimits`, `GrowthNear`, `GrowthMusa`, `GrowthMusaEnough` | the expansion `s / 12` (its use is `musa_later_mean`) |
| Theorem 6 | A ceiling of `P` over an interval of shapes. | any events, any stretches | `chord_ceiling`, `growth_ceiling`, `musa_ceiling`, `steep_ceiling` | `GrowthCeiling`, `GrowthMusaCover`, `GrowthMusaSteep` | |
| Theorem 7 | Ceilings beyond the intervals, (1) to (4). | the page's | `growth_far_end`, `growth_far_end_cox`; `growth_all_at_once`; `growth_low_shapes`; `musa_end`, `musa_end_any` | `GrowthCeiling`, `GrowthCeilingEnds`, `GrowthMusaEnd` | |
| Theorem 8 | That there is no best fit, from the slopes and a cover; and where the mean time is just that of a constant rate. | the page's | `growth_none_near`, `growth_none`, `musa_none_near`, `musa_none`, `musa_tie`, `musa_slope_zero` | `GrowthCeiling`, `GrowthMusaCover` | |

Theorems 9 to 12 with Lemmas 4 and 5 are not here yet; Theorems 13 to 23 have a note of their own (`growth_end.md`).

**The definitions.** A `History` has events at the times `x`, with a weight each, counts `n` in the intervals from `l` to `r`, and the stretches from `a` to `e`; every event is in a stretch. The log-likelihood is that of a Poisson process without the logs of the factorials of the counts. On the page two stretches of one system of which
the second starts as the first ends are one; here the two may be left apart, which changes nothing in the theorems but Theorem 3, whose stretches are then those of the page. A model of the table is a `Kind`; `power` is `CrowAMSAA` and `Duane`. `Timed` is what the page assumes of failures at the time 0. `prof` is `P` without the sum of
the logs of `h` at the failures, in which no shape is. A best curve is `BestCurve`, in the scale `A` and the shape `s`; the parameters of the package are one-to-one with them. A climb is that of the first page (`IsClimb`), in `log A` and `s`; "better than every limiting process" is `GoodStart`. "Peaks" in Theorem 4a are the peaks of `P`.

**More than the page.** Theorem 3 for one stretch has the climb as well as "strictly concave". In Theorem 7 (2) the first bound of (4) and the theorems on limits the weights need not be whole numbers.

**Another proof than the page's.** Lemma 2 has its inequality for any weights and not only for halves. Lemma 3 uses no slope of the law: `F` of a log-concave function is log-concave in the form with four points, so `F / G` does not rise, and integrated once more that is `H F <= G^2`. In Theorem 3 that a power law from 0 meets the first condition follows
from `P` going to minus infinity. In Theorem 4 there is a shape on each side at which `q` is lower, in the place of the limits.

**The effort clock.** That everything holds with the effort in the place of the time is a change of the variable: the package gives the effort at each time to the same likelihood. It is not a theorem here.

**Tried against the package.** On 700 random samples of the seven models with one to three systems, with late entry, failures at known times or counts, the log-likelihood of these definitions was that of the package (to 5e-15; for `RayleighDefects` to 5e-7 where an interval far out holds next to nothing), and `C - D` and its slopes
those of `_shape_cover.py`. On 679 random samples `best_answer` said of 652 whether there is a best fit, each time as the conditions of Theorems 2 and 3 do; the other 27 it leaves open. The ceilings of Theorem 7 (2) to (4) and the shape of `falls_from_a_tie`, written out from the statements here, were those of the code on 3000 random samples (to 1e-9, the
quadrature's error).

**Not theorems.** What is said of rounding, and that the halving of the intervals ends.

**Found wrong on the page.** Nothing so far.
