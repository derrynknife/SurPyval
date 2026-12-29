# Machine-checked proofs

[Lean](https://lean-lang.org) checks every step of the proofs in this folder. What is left to a reader is whether a
theorem says what it should: its statement and the definitions in it.

## What is proven here, in plain words

A *peak* is a point that is higher than every other point near it, in all the parameters at once. A *top* is one near which nothing is
higher. *One age explains a row* if the unit could have failed at just that age, by what is known of it: a failure at 5 only 5, a unit
running at 5 any age from 5 on, one found failed at 5 any age up to 5. *Late entry* means that a unit was under watch only from some age on. *Right truncation* means that a unit is in the data only
because it had failed by some age. *Any rows* are failures at known ages, units still running, units found failed, and failures between
two ages. The data have to make sense (`Row.Legal`): ages in order and inside their windows, weights above 0.

*Full rank*: no combination of a constant and the covariates, but the one of zeros only, is 0 in every row that says something. A row
says nothing if all that is known is that the unit is in its window. In the regressions of the normal law the age, or its log, has
the mean *constant* + coefficients times covariates, and the *spread* `sigma`, the same for every unit. That is
`LogNormalAFT` (the constant is `mu`); `AcceleratedLife` with a Normal whose life is a linear sum (`Linear`, `GeneralLinear`); and with a LogNormal whose log
life is one (`GeneralLogLinear`, `Power`, `Exponential` and the like). In the life models the constant is a parameter of the life model: `a` in `Linear`
and `GeneralLinear`, `log c` in `GeneralLogLinear`, `log a` in `Power`. The covariates are those of the sum: `log V` in `Power`, `1 / V` in
`Exponential`. It is not `NormalAFT`, whose spread changes with the covariates,
nor a Normal with a `Power` life, nor a LogNormal with a `Linear` one.

| In one sentence | For which data | Theorem | File |
| --- | --- | --- | --- |
| **One Weibull** | | | |
| At each shape there is one best scale at most. | Any rows, any truncation; some row says something | `rate_shape` | `Rate.lean` |
| The peaks are, one to one, those of a single curve: the highest log-likelihood that each shape can have. | The same | `peaks_of_curve` | `OneCurve.lean` |
| There is one peak at most, and a peak is the best answer. | Any rows, no truncation; a failure at a known age, or two different ages at which anything is known | `one_top_no_windows`, `top_is_best_no_windows` | `NoWindows.lean` |
| The same. | Failures at known ages, at least one, and units still running; late entry | `one_top_followed`, `top_is_best_followed` | `LateEntry.lean` |
| A point at which both slopes are 0 is the best answer. | As in the two rows above | `flat_is_best_no_windows`, `flat_is_best_followed` | `OnePeakPH.lean` |
| There is a best answer exactly if no one age explains every row. | Any rows, no truncation; a failure at a known age, or a range that starts after age 0 | `best_iff_no_windows` | `Existence.lean` |
| There is a single best answer exactly if, besides, the units found failed have the higher mean log age. | Units found failed and units still running only, no truncation | `best_iff_only_censored` | `Existence.lean` |
| There is a best answer exactly if no one age explains every row. | Failures at known ages and units still running, late entry, some unit watched from the start | `best_iff_from_start` | `LateEntry.lean` |
| There is one exactly if, besides, the mean log age of the failures is later than the middle of the time watched. | The same, but every unit came late | `best_iff_late` | `LateEntry.lean` |
| If one Weibull is more likely than all with either of two shapes, and its shape is between them, there is a peak between them. | Any rows, any truncation, if every shape has a best scale | `exists_peak_between` | `Between.lean` |
| There is no limit to the number of peaks: for every `K` some data give at least `K`. | Units found failed and units still running, some in windows closed on both sides | `many_peaks` | `ManyPeaks.lean` |
| 200 given units have at least three peaks. | The table of Theorem 7 of `counting_peaks.rst` | `three_peaks` | `ThreePeaks.lean` |
| **Those 200 units have exactly three peaks**, with shapes between 0.12 and 0.137, between 0.88 and 0.93, and between 4.3 and 4.9. | The same 200 units | `exactly_three`, `three_exactly` | `CountOf200.lean` |
| Those 200 units have a best answer. One of them is a peak, and all have a shape between 0.89 and 0.92. So neither the peak below 0.4 nor the one above 2 in `three_peaks` is the best. | The same 200 units | `best_of_200` | `BestOf200.lean` |
| A ceiling over a strip of shapes, for all scales at once: the value in the middle, the most that it rises along a line of rates, and what a better rate adds. These are the numbers SurPyval works out. | Any rows, any truncation | `ceiling_over_strip` | `CeilingRows.lean` |
| A ceiling for all small shapes, from bounds at one rate for each. | The same | `ceiling_small_shapes` | `CeilingNumbers.lean` |
| A ceiling for all shapes from `B` on: that of other, worse rows at `B`. | Any rows without a failure at a known age, any truncation | `ceiling_from_worse_rows` | `CeilingEnds.lean` |
| A ceiling for all shapes from `B` on: two closed bounds. | Failures at known ages with any other rows, any truncation, if some row ends early and another starts late | `ceiling_large_shapes` | `CeilingEnds.lean` |
| **A ceiling for a normal law** over a strip of spreads, for all means at once: the value in the middle, the rise along a line of means, and what a mean off that line adds. These are the numbers SurPyval works out, from integrals at the middle of the strip. | Any rows, any truncation; a strip that goes on to the spread without end asks that no stretch without an end has an exponent that rises that way | `normal_ceiling_over_strip` | `NormalStrip.lean` |
| The same for all spreads up to `s0`, without a failure at a known age: the ceiling of other, worse rows at `s0`. | Any rows without a failure at a known age, any truncation | `normal_ceiling_from_worse_rows` | `NormalEnds.lean` |
| For all spreads up to `s0`, with failures at known ages: two closed bounds. | Any rows, any truncation, if some row ends early and another starts late, and known ages lie inside their windows | `normal_ceiling_small_spreads` | `NormalEnds.lean` |
| For all spreads from `1 / t` up: a sum of one number for each row, which depends on the mean over the spread only. | Any rows, any truncation; ages moved and scaled to lie from 0 to 1 | `normal_ceiling_large_spreads` | `NormalLevel.lean` |
| **A ceiling for a Gompertz** over a strip of shapes of any sign, 0 included, for all rates at once. | Any rows, any truncation | `gompertz_ceiling_over_strip` | `GompertzStrip.lean` |
| The same for all shapes from `-B` down: a sum of one number for each row, which depends only on the hazard that is to come in all. For all shapes from `B > 0` up a Gompertz is a Weibull on `e^age`, and has its ceilings. | Any rows, any truncation; each failure at a known age at least `1 / B` after its entry | `gompertz_ceiling_steep_down`, `gompertz_is_weibull` | `GompertzStrip.lean` |
| Two ends and the strips between them leave no Weibull out. | Any rows | `walk_covers` | `CeilingEnds.lean` |
| **With one parameter there is one peak at most**, over the scale at any shape that is held: the Exponential (shape 1) and the Rayleigh (shape 2). | Any rows, any truncation | `one_scale_top` | `OneNumber.lean` |
| When there is a best Exponential, or Rayleigh: exactly if some row starts after its window does, and either a unit is known to have failed in a window without an end, or `sum n ((l + r) / 2 - (p + q) / 2)` over the windows with an end, less `sum n (p - l)` over the others, is above 0 (all ends as `x`, or `x^2`). | The same | `exponential_best_iff`, `rayleigh_best_iff`; at any shape `one_scale_iff` | `OneNumber.lean` |
| **No peak at small shapes**: a shape `B` from the data up to which no Weibull is a peak. There is one exactly if some unit that ran for a while is known to have failed, not at once and not in a window with two ends. | Any rows, some unit watched from the start that lived to some age | `no_flat_small`, `no_peak_small`, `small_end_iff` | `SmallShapes.lean` |
| **No peak at large shapes**: a shape `B` from the data from which on no Weibull is a peak. There is one if no one age explains every row: some unit is known to have failed by an age before `P`, and before the end of its window. `P` is the greatest age to which a unit was seen to run after its entry. | Any rows | `no_flat_large`, `no_peak_large`, `large_end_there` | `LargeShapes.lean` |
| **The count of the peaks**: cut the shapes between the two ends into strips. On each either no point has both slopes 0, or the slope of the likelihood on the curve of the best rates moves one way and is not 0 at the ends. Then there are exactly as many peaks as strips on which it goes from above 0 to below 0. | Any rows that say something | `peaks_counted`, with the two ends `peaks_counted_whole`; one strip `peaks_on_strip` | `CurvePeaks.lean` |
| **The same with the page's three kinds of strip**, each shown by ranges of numbers: how far the best rate can be from a line, and in what range the slope of the curve and the slope of that are. | The same | `peaks_counted_page`; `rate_near`, `slope_in_range`, `bend_in_range`, `first_by_start`, `first_by_rate` | `StripKinds.lean` |
| **A LogLogistic, and a Logistic, with one entry age for all, has one peak at most**, and it is the best answer. | Failures at known ages and units still running, all under watch from the same age on | `loglogistic_flat_best`, `loglogistic_top_best`; `logistic_flat_best`, `logistic_top_best` | `LogisticEntry.lean` |
| When there is one: exactly if `a0 < H`, and not all failures are at the greatest age at which anybody was seen. `H` is the number of failures over the sum of the `n log(x / l)`, and `a0` the root of `sum n (1 + d) (x / l)^(-a0) = sum n`, `d = 1` for a failure; for the Logistic `x - l` is in the place of `log(x / l)`. The page has `D > 0` for `a0 < H`: that is the same. | The same | `loglogistic_best_iff`, `logistic_best_iff`; in the page's words `loglogistic_best_iff_page`, `logistic_best_iff_page` | `LogisticEntry.lean` |
| On complete data the best shape is the one root above 0 of `P(b)`, a sum over the failures, and there is one best Weibull. | Failures at known ages, watched from the start, with counts or weights, at two different ages | `complete_best_iff`, `complete_best_unique`, `shapeP_root` | `CompleteWeibull.lean` |
| Newton's steps on `P` from any shape that is not below the best one never pass it, never rise, and go to it. So they need no check. | The same | `newton_from_above`, `shapeP_bend` | `CompleteWeibull.lean` |
| Where to start: with `M` the largest log age less the mean and `N` the number of failures, the best shape is between `1 / M` and `(1 + log N) / M`; and a formula makes a shape that is too small one that is not. | The same; whole counts for the upper bound | `shape_bounds`, `shape_bound_count`, `from_below` | `CompleteWeibull.lean` |
| With two ages, as often each, the best shape is `2 t / log(x2 / x1)`, with `t tanh t = 1`. | Two different ages | `two_ages` | `CompleteWeibull.lean` |
| With running units too the best shape is the one root above 0 of `P(b)`, now a sum over all units. There is a best Weibull exactly if the failures are not all at one age that no unit ran past. | Failures at known ages and units still running, watched from the start, with counts or weights | `running_best_iff`, `running_best_exists_iff` | `OneWayWeibull.lean` |
| The steps that SurPyval takes, from any shape above the best one, go down, never pass it, and go to it. So they need no check. | The same, with up to `10 e^16` running units to a failure (up to 10 the steps are Newton's) | `one_way`, `one_way_is_newton` | `OneWayWeibull.lean` |
| Newton's steps on `e^(A b) P(b)` do so for any number of running units, if `A` is as large as the log of the mean age of the failures over the earliest age (that mean is the geometric one). | Failures and running units | `one_way_any` | `OneWayWeibull.lean` |
| Where to start: two bounds, and from a shape that is too small one step to one that is not. And when to stop: how far off the shape in hand can be, as a share of the best one, and how much higher any Weibull can be than the best one of that shape. | The same | `running_bounds`, `one_over_mean`, `look_error`, `stop_bound` | `OneWayWeibull.lean` |
| The same rule for when to stop, for a Gumbel, which is the Weibull of `exp(age)`, and for a GumbelLEV, which is a Gumbel of the ages turned round. | Failures at known ages, with units still running (Gumbel) or units found failed (GumbelLEV), watched from the start | `gumbel_is_weibull`, `gumbel_stop_bound`, `lev_stop_bound` | `GumbelStop.lean` |
| Factors with two ends to fall back on: from any start between two ends with the best shape between them, the shapes go to it, whatever the factor is. Each look from which a factor is taken has at most half the error of the last such look, and each look at a mean halves the bracket on the log scale. | The same | `guarded_converges`, `factor_halves`, `mean_halves` | `GuardedShape.lean` |
| How many looks that takes at most until the error is `1 / (128 ν B)`, `ν` the number of units to a failure: `3 + log2(128 ν B^2) + log2 max(1, 384 ν^2 B^3 log B)`. | The same, from the ends `1 / M` and `B / M`, `B` by Lambert's function | `guarded_looks_page`, `product_bound`; for any error `guarded_looks` | `GuardedShape.lean` |
| Newton's factors, and Halley's, go to the best shape from any shape that is off by at most `1 / (120 ν b* M)` on the log scale. Four of Newton's leave at most `5.3e-21`, and three of Halley's `2.7e-32`. A place on the page's grid is near enough, and so is the look at which the guarded factors end. | The same, `M` the largest log age above the mean one of the failures | `products_converge`, `factors_near`, `grid_near`, `look_near` | `ProductShape.lean` |
| With late entry a shape is the best one exactly if the mean log age under watch, each moment weighted by the number of units under watch and `age^shape`, is the mean log age of the failures. | Failures at known ages and units still running, each under watch from an age of its own | `late_shape_iff` | `LateLook.lean` |
| One look at any shape says how far off the best one is, and that there is one, if a number `q` of that look is at most one half. From `q ≤ 1/4` Newton's steps go to the best shape. | The same. If all units came late the root can be 0 or below, and then there is no best Weibull | `late_look_start`, `late_look_late`, `late_steps_start`, `late_steps_late` | `LateLook.lean` |
| The search with two ends, and places proposed by any means at all: after `2 h + 1 + J` looks the next one has `q ≤ 1/4`. `J` is how often a proposal may be taken because the error, and not the range, has halved. | The same; `h` from the first two ends: `2^h ≥ (R c + 6) log(c / l) / 0.214`, or `2^h ≥ 4.5 R (c - l)` if all units came late | `late_search_start`, `late_search_late`, `hunt_width` | `LateSearch.lean` |
| Two ends to start that search from: a shape that is not below the best one, and one that is not above it. | The same | `late_upper_end`; `late_lower_end_page` with units watched from the start, `late_lower_end_late` with none | `LateEnds.lean` |
| The same for any law with the hazard `m k(t) e^(θ g(t))`, a Gompertz among them: the best `θ` is the one root of `E[g] = ` the mean of `g` over the failures. When there is a root, on which side of 0, and how far off one look says it is. | `g` bounded over the time under watch, and not constant | `tilted_best_iff`, `bounded_root_iff`, `bounded_root_place`, `slowBend_bounded` with `SlowBend.look` and `SlowBend.steps` | `TiltedMean.lean`, `OneLook.lean` |
| A Gompertz is the best one exactly if the mean age under watch, each moment weighted by the number of units under watch and `e^(shape age)`, is the mean age of the failures. There is one at most, and one exactly if some failure came before an age that some unit reached. Its hazard rises exactly if the plain mean age under watch is below that of the failures. One look says how far off it is. | Failures at known ages and units still running, each under watch from an age of its own; any number as the shape, as in `Gompertz` | `gompertz_best_iff`, `gompertz_one_best`, `gompertz_best_exists_iff`, `gompertz_rising_iff`, `gompertz_look`, `gompertz_steps` | `GompertzRows.lean` |
| Failures of several causes with one Weibull shape: the log-likelihood with the rates taken out is strictly concave in the shape for all data, so there is one best answer at most. It is the best plain Weibull on the same ages, with its rate shared out by the numbers of failures. | Latent times, independent, one for each cause; failures with known causes and units still running, with late entry; a failure of each cause | `causes_profile_concave`, `causes_one_best`, `causes_best_iff` | `SharedShape.lean` |
| **One LogNormal** | | | |
| There is a best answer exactly if the mean log age of the failures is later than the middle of the time watched and no one age explains every row: the condition of a Weibull. | Failures at known ages, at least one, and units still running; late entry, and every unit came late | `lognormal_best_iff_late` | `LateNormal.lean` |
| There is a best answer exactly if no one age explains every row. | The same, but some unit was watched from the start | `lognormal_best_iff_from_start` | `LateNormal.lean` |
| **A Weibull regression** (`WeibullPH`), any number of covariates of full rank | | | |
| The peaks in scale, shape and coefficients are, one to one, those of a single curve in the shape. | Any rows, late entry, no right truncation | `ph_peaks_of_curve` | `OneCurvePH.lean` |
| There is a best scale with best coefficients at every shape, or at none, and a condition on the covariates says which; if at none, there is no top. | The same | `best_iff_notSeparated`, `best_at_every_shape`, `no_top_if_separated` | `Separation.lean` |
| There is one peak at most, and a peak is the best answer. | Failures at known ages and units still running, late entry | `ph_one_top_followed`, `ph_top_is_best_followed` | `OnePeakPH.lean` |
| The same. | Any rows, no truncation; ages and covariates that tell the shape and the coefficients apart | `ph_one_top_no_windows`, `ph_top_is_best_no_windows` | `OnePeakPH.lean` |
| There is a best answer, and only one, exactly if no rule (an age for each unit whose log is linear in its covariates) explains every row and the covariates do not separate the rows. | Any rows, no truncation; a failure at a known age, or a range that starts after age 0 | `ph_best_iff_no_windows`, `ph_one_best_no_windows` | `ExistencePH.lean` |
| There is a best answer exactly under the same two conditions. | Failures at known ages and units still running, late entry, some unit watched from the start | `ph_best_iff_from_start` | `LateEntryPH.lean` |
| There is one exactly if, besides, the likelihood rises from the best law whose hazard is constant in the log of the age. | The same, but every unit came late | `ph_best_iff_late` | `LateEntryPH.lean` |
| There is a single best answer exactly if, besides the two conditions of `ph_best_iff_no_windows`, the likelihood rises from the best law in which the age does not matter. | Units found failed and units still running only, no truncation; covariates of any rank | `ph_best_iff_only_censored` | `OneLookPH.lean` |
| If one unit that was watched from the start failed at a known age, there is a best answer exactly under the same two conditions: no rule explains every row, and the covariates do not separate the rows. | Any rows, late entry, no right truncation | `ph_best_iff_one_from_start` | `LateEntryAny.lean` |
| If every unit came late and the two conditions hold, there is one exactly if some regression is as high as every law whose hazard is constant in the log of the age. It is enough that the likelihood rises from the best of these. | Any rows, every unit came late, no right truncation | `ph_best_iff_reaches_edge`, `ph_best_of_rises` | `LateEntryAny.lean` |
| The peaks with a shape below some shape are, one to one, those of a single curve. The shape is one at which every row has the *middle rule*: the middle of what is known is not before the middle of the window, on the scale `x^shape`. | Any rows, late entry and right truncation, if there is such a shape: each row in a window with an end has the rule at some shape (`middleRule_somewhere`) | `ph_peaks_of_curve_below` | `OneCurveBelow.lean` |
| At the shapes up to that one there is a best scale with best coefficients at all, or at none. | The same | `best_below`, `best_iff_middleRule` | `OneCurveBelow.lean` |
| The shapes at which a row has the middle rule are all, none, or those up to some shape. For a failure at `x`, watched from the start and in the data because it came by `r`, that is `log 2 / log(r / x)`. | One row | `middleRule_shapes`, `middleRule_exact` | `OneCurveBelow.lean` |
| A row has it at some shape exactly if `l = 0 < a`, or `l > 0` and `a b > l r`. So a unit found failed in a window with an end has it at none. | One row, known to be between `a` and `b` in the window from `l` to `r`, and not just in its window | `middleRule_somewhere` | `OneCurveBelow.lean` |
| Without the middle rule a row is not concave in the log of its rate, so this proof ends there. | One row | `concave_iff_middleRule` | `MiddleRule.lean` |
| With right truncation the best answers need not lie on one curve in the shape: three failures, two of them right truncated, have two best answers with the same shape. | The three failures of Theorem 5a of `ph_one_curve.rst` | `two_best_at_one_shape` | `TwoBest.lean` |
| If a rule explains every row there is no best answer: the likelihood has no limit. | Any rows, any truncation, any covariates; a failure at a known age | `none_if_rule_windows` | `Groups.lean` |
| The highest log-likelihood that a shape can have, over all scales and coefficients, has a highest value. There is a best answer exactly if, at some shape where it is highest, each group in which no unit failed in a window without an end passes a test: the middles of its windows, on the scale `x^shape`, are on the whole later than the middles of what is known. | Any rows, any truncation; covariates that name groups, a unit alive at some age in each group, a unit from the start that failed at a known age or in a later range, and no rule that explains every row | `shapeBest_highest`, `groups_best_iff` | `Groups.lean` |
| There is a best answer exactly if no rule explains every row, however the other units were cut off. | The same groups, each with a unit that failed in a window without an end; a unit from the start that failed at a known age | `groups_best_iff_no_rule` | `Groups.lean` |
| If the shape is held, some scale and coefficients are the best exactly if each group in which no unit failed in a window without an end passes that test. | Any rows, any truncation; covariates that name groups, a unit alive at some age in each | `best_at_shape_iff` | `Groups.lean` |
| The likelihood can run off in three ways only: failures that become rare without limit, a shape that falls to 0, and a shape that grows without limit along a rule that explains every row. Each time it falls without end or tends to the likelihood of a smaller problem, and there are finitely many of these. | Any rows, any truncation, any covariates of full rank; if a rule explains every row, no failure at a known age | `runs_off_to_a_way`, `way_is_limit`, `finitely_many_ways` | `EveryLimit.lean` |
| There is a best answer exactly if some regression is at least as high as every one of those limits. | The same | `ph_best_iff_reaches_every_limit` | `EveryLimit.lean` |
| If there is no rare way and no flat way there is a best answer if no rule explains every row, and with a failure at a known age only then. | Any rows, any truncation, any covariates of full rank | `ph_best_of_no_way` | `EveryLimit.lean` |
| The test for groups above, whenever the units came. | Any rows, any truncation; covariates that name groups, a unit alive at some age in each | `groups_best_iff_any` | `EveryLimit.lean` |
| Without a failure at a known age there is no best answer if a rule explains every row and none starts or ends inside its window at just the age of the rule. | Any rows, any truncation, any covariates; some row that says something | `none_if_rule_loose` | `EveryLimit.lean` |
| **A LogNormal or a Normal regression** with one spread (see above the table), any number of covariates of full rank | | | |
| The peaks in the spread, the constant and the coefficients are, one to one, those of a single curve in the spread. | Any rows, any truncation | `lognormal_peaks_of_curve`, `normal_peaks_of_curve` | `NormalRegression.lean` |
| At each spread the log-likelihood is strictly concave in the constant and the coefficients together. | The same | `strictConcave_lognormalLik`, `strictConcave_lineLik` | `NormalRegression.lean` |
| There is a best constant with best coefficients at every spread, or at none, and a condition on the covariates says which; if at none, there is no top. | Any rows, any truncation; for the LogNormal it is `NotSeparated`, the condition of a Weibull regression at a shape without right truncation | `lognormal_best_iff`, `no_lognormal_top_if_separated`; `normal_best_iff`, `normal_best_at_every_spread`, `no_spread_top_if_separated` | `NormalSeparation.lean` |
| The variance of a normal law that is cut to a stretch grows with the stretch. | No data: a fact on the normal law | `spread_lt` | `NormalStretch.lean` |
| **A probability plot** (`how="MPP"`) | | | |
| One least-squares line, no other as good, and it rises, so that it is a member of the family. How far any other line is from it is a formula. | Points of which none has a later age and a lower position than another, and two that differ in both: failures at two different ages, with positions that rise from one age of failure to the next (`rises_of_plot`) | `line_best`, `line_excess` | `Plotting.lean` |
| The same for the line through the origin. | The Exponential and the Rayleigh; ages above 0, one position above 0 | `ray_best` | `Plotting.lean` |
| With an offset: there is a best one exactly if some offset has a correlation at least as high as the ages themselves have; and, if a unit is known to have failed before the first plotted age, as the plot has at the offset of that age. | The same, with failures at three different ages in the first case | `offset_best_iff_first`, `offset_best_iff_before` | `Plotting.lean` |
| It is enough that the plot against the ages bends down: the least-squares parabola has its second coefficient below 0. | Failures at three different ages, none known earlier | `offset_best_of_bend` | `Plotting.lean` |
| With three different plotted ages the correlation has one peak at most in the offset. It is where the line goes through the mean point of each age, and there it is the best offset. Whether there is one is two comparisons of a ratio of the ages with one of the mean positions. | Three ages, each perhaps of several points, with mean positions that rise | `three_ages_one_peak`, `three_ages_best_iff`, `three_ages_line`, `three_ages_best_exists_iff` | `ThreeAges.lean` |
| The fitted place and spread of the ages `u + b z` are those of the `z`, moved by `u` and stretched by `b`. So `betaHat / beta` and `betaHat log(alphaHat / alpha)` are the same whatever the true Weibull. | Positions that depend on the order of the rows and on which of them failed, and on nothing else; either direction of the line | `pivot`, `pivot_ratios`, `pivot_weibull`, `pivot_ray` | `PlotPivot.lean` |
| The slope of the line by y on x is the square of the correlation times that by x on y; they are the same exactly if the points are on a line. | Any plot that rises | `slope_two_ways`, `slope_two_ways_eq`, `ray_two_ways` | `PlotPivot.lean` |

**What is not in Lean:**

- That the package's search finds these peaks, and its arithmetic. The theorems are about the exact likelihood. For the ceiling of a Weibull every
  inequality that SurPyval uses has its theorem (the table below). Two things are outside: that the code works out the numbers which the theorems name
  (its formulas, the scaling of the log ages, the rows made into stretches), which was read and tested, not proven; and that its floating point numbers are
  rounded outwards (`surpyval/utils/enclosures.py`).
- Of the probability plots: whatever is about chance (that the bounds from the pivot are exact, and that the line goes to the truth), how many peaks there are over
  the offset for more than three ages, that a fit in hand has the best offset, and the offset of an Exponential or a Rayleigh (Theorems 3, 29 and 31 of `other_measures.rst`, Lemma D, the second
  half of 27, and the paragraph after Theorem 1).
- The ceiling for a Gumbel and a GumbelLEV. A Gumbel is a
  Weibull on `exp(y)`. A GumbelLEV is one with the ages turned round; but then a failure at the end of its window is one at the start of it, which the
  theorems do not allow (`Row.Legal`).
- How many peaks one curve has, for data other than the 200 units: `exactly_three` is for those. For any rows the theorem is in Lean (`peaks_counted_page`), but **for other data the arithmetic of the strips rests on the program** (`_curve_count.py`): that the sums of Theorems 16 and 17 are below 0, that its ranges hold what `StripData` asks for or (d) holds, that the ranges do not hold 0, and the signs at the ends. The shapes of the strips are above 0 (`CurvedStrip`), so a count that begins at the shape 0, as the program's does where every window starts after 0, is on the page but not in Lean. For the 200 units the ends are done by hand and the strips by
  `UnitsCount.lean`.
- How high the limits of `ph_best_iff_reaches_every_limit` are, for given data, and a condition on the rows alone. Each is the likelihood of a smaller problem that has to be
  solved. Of `truncated_regressions.rst` Corollaries 5, 7, 10 and 11 (b) and (c), Theorem 15 (c), and the second and third part of Corollary 9 are not in Lean, nor that the
  edge has one best law.
- Of the ceiling for a normal law: Theorem 13 for a regression (the theorems are for one mean); that the integrals which SurPyval takes, by a Gauss rule and cut where the integrand is
  small, are the ones named, within what it allows for; the rounding (its numbers are plain ones, with a margin that is an estimate, and not rounded outwards as those for a Weibull are); that moving and scaling the ages adds a constant; and that the highest value of the sum of `LineRow.level` over `c` is found by chords.
- Which Weibull regressions with right truncation have one curve beyond the shapes of the middle rule. `two_best_at_one_shape` shows that not
  all have.
- When a LogNormal has a best answer with right truncation, or with units found failed or ranges; and that it has one peak at most (Theorem 8a of `truncated.rst`).
- When a LogNormal or a Normal regression has a best answer over all spreads. The table says when it has one at a given spread.
- Any other distribution, and the other families of Theorem 8 of `counting_peaks.rst`.
- Parts (c) and (d) of Theorem 1 of `counting_peaks.rst` and of `ph_one_curve.rst`: the slopes of the curve, and when a top is a peak.

## The solved Logistic and LogLogistic

The theorems of `docs/proofs/logistic_solved.rst`. The rows are of the four kinds (failed at a known age, still running, failed by an age, failed between two), in any number, each with a count or weight above 0 and any finite number of covariates, none included. No row has a late entry or a right truncation. The likelihood is the
product of the chances of the rows under the Logistic (the density for a known age), `logisLik` in `LogisticSolved.lean`; that of the LogLogistic is `loglogisLik` in `LogisticAges.lean`.

| The page | In one sentence | Theorem | File |
| --- | --- | --- | --- |
| **Lemma 1** | Minus the log-likelihood is, but for a number, a sum of convex functions of one number each, with their slopes and second slopes. | `lineLogLik_eq`, `row_log` | `LogisticSolved.lean`, `LogisticConvex.lean` |
| **Theorem 1** | In the numbers of the line, `1 / σ`, `-μ / σ` and the coefficients, the log-likelihood is concave; strictly if the rows determine the unknowns. | `lineLogLik_concave`, `lineLogLik_strictConcave` | `LogisticSolved.lean` |
| | So there is one best answer at most, and no other place where the slope is 0. | `logistic_one_best`, `logistic_flat_best` | |
| **Theorem 2 (a)** | With a failure at a known age or between two there is a best answer exactly if no direction, but 0, with `b` not falling agrees with every row. | `logistic_best_iff` | |
| **Theorem 2 (b)** | For units that were only looked at the log-likelihood is concave for every `b`; there is a best answer exactly if no direction agrees with every row and the one highest place of all has `b > 0`. | `lookedLik_concave`, `looked_highest`, `logistic_best_iff_looked` | |
| Theorem 2 without covariates | (a) there is a best answer exactly if no one age explains every row; (b) there is a best answer, and one only, exactly if no one age explains every row and the units found failed were found at a later age, on average, than those still running were seen. | `logistic_plain_iff`, `logistic_plain_iff_looked` | `LogisticAges.lean` |
| **Theorem 3**, Newton's steps | The halving ends at every step, and from any start with `b > 0` the steps go to the best answer, if there is one and the rows determine the unknowns. | `Looks.halving_ends`, `logistic_newton`, `loglogistic_newton` | `LogisticNewton.lean` |
| **Lemma 2** | At `θ + h` the second slope is, in every direction, at least `e^(-M |h|)` times what it is at `θ`, as long as `b` is still above 0 at `θ + h`. | `Looks.bend_slow` | `LogisticLook.lean` |
| **Theorem 4**, one look | If the matrix of second slopes is positive definite and `u = λ M ≤ 1/2`, there is a best answer, one only; the log-likelihood is below its by at most `(u + (1 - u) log(1 - u)) / u² · λ²`; and it is at most `-log(1 - u) / M` away. | `logistic_verified`, `loglogistic_verified` | `LogisticVerified.lean` |
| | That bound is at most `1.23 λ² / 2`; and `g` and `H` are the slopes and second slopes of minus the log-likelihood. | `verified_simple`, `lineLogLik_slopes` | |
| the LogLogistic | Its best answer is that of the Logistic on the logs of the ages, so all of this holds for it. | `isLoglogisBest_iff`, `loglogistic_one_best`, `loglogistic_best_iff_dir`, `loglogistic_plain_iff`, `loglogistic_plain_iff_looked` | |

In Theorem 4 `M` is any number that is at least each of those that the page takes the largest of (`Covers`), so the largest too.

**What these theorems do not cover.** Late entry and right truncation, which the page leaves out as well; the package's code, and its rounding. Theorem 2 for covariates asks that the rows determine the unknowns, as the page does. Of Theorem 3 its last sentence is not in Lean: that from some step on `s = 1`, and each distance is then at most a constant
times the square of the one before. The bounds of Lemma 1 on the change of the second slopes are in Lean as what they come to over a whole step (`lookBend_slow`, `gap_slow`), not as bounds on a third slope.

As a check of the definitions, and no part of a proof: on 400 random samples of up to 8 rows of all kinds, without covariates, the likelihood is that of `Logistic` to 1.1e-14, there is a best answer by Theorem 2 exactly where `Logistic.fit` gives one, and at 792 places near a best answer it was within both bounds of Theorem 4.

## The non-parametric models

The theorems of `docs/proofs/nonparametric.rst`. A rival is always **any probability measure**, never only a curve with steps at the failure ages. The rows, their chances and the likelihood are in
`NonparametricData.lean`, a short file to compare with the page. The likelihood there is a product of chances and not a sum of logs, so a row with the chance 0 makes it 0, and nothing rests on what Lean takes for the log of 0.

| The page | In one sentence | Theorem | File |
| --- | --- | --- | --- |
| **Theorem 6**, Kaplan-Meier | Of all distributions there is a best one exactly if the Kaplan-Meier estimate is above 0 at every entry. | `kaplan_meier_iff` | `KaplanMeier.lean` |
| the same in plain words | There is none exactly if at some age every unit that is watched fails, and another enters at that age or later. | `kaplan_meier_iff_plain` | |
| "Then the estimate is one" | Every distribution with the Kaplan-Meier curve up to the last age seen is a best answer, and there is such a distribution. | `kaplan_meier_best`, `exists_kaplan_meier` | |
| "the shares are fixed at every failure time" | At every best answer the share of those left that fails at a failure age is `d / r`. | `best_shares` | |
| "the product is the least upper bound and nothing reaches it" | If there is no best answer. | `lik_near`, `lik_lt_of_no_best` | |
| from a distribution to its shares | The likelihood of any distribution is at most the product of its shares at the failure ages. | `lik_le_sharesLik` | |
| Nelson-Aalen, Fleming-Harrington | With any failure these curves are not a best answer. | `nelson_aalen_not_best`, `fleming_harrington_not_best` | |
| **Lemma 1**, masses on sets | There are points as the page chooses them, and for every distribution there are masses on them that give no row a lower chance. | `exists_points`, `masses_enough` | `MassesOnSets.lean` |
| **Theorem 1** | There is always a best answer, with masses on those points. | `exists_setBest` | |
| **Theorem 2** | The log-likelihood is concave; from anything less likely than another distribution every step towards that one gains; each row's chance is the same at every best answer; and whatever gives the rows those chances is a best answer. | `log_setLik_concave`, `no_lower_peak`, `same_chances`, `best_of_same_chances` | |
| **Theorem 3**, the ceiling | From any fit that gives every row a chance, every distribution is at most `exp(max G - N)` times as likely, one that gives a row the chance 0 included. | `ceiling`; with logs `log_ceiling` | |
| | It is enough to look for the largest `G` at the chosen points; it is never below `N`; and it is `N` exactly at a best answer. | `gain_le_of_points`, `exists_gain_ge`, `best_iff_gain` | |
| **Theorem 5**, Turnbull | For one lifetime each innermost interval has the same mass at every best answer. | `turnbull_unique` | |
| | A best answer has no mass elsewhere (for sets of any kind); and an innermost interval is what the rows that hold it share. | `no_mass_outside`, `innermost_eq` | |
| **Theorem 4**, the EM | It never makes the rows less likely. | `em_never_falls` | `EM.lean` |
| | After `t` steps from masses `p0`, all above 0, it is within `N / (t + 1) * sum p* log(p* / p0)` of the best. | `em_rate` | |
| | From equal masses on `K` points it is within `N log K / (t + 1)` of every distribution. | `em_rate_equal` | |
| **Theorem 7**, Aalen-Johansen | With causes: of all distributions of the pair of the age and the cause there is a best one exactly under the condition of Theorem 6. | `aalen_johansen_iff` | `AalenJohansen.lean` |
| | Then every distribution with the Aalen-Johansen incidences is one, and there is such a distribution. | `aalen_johansen_best`, `exists_aalen_johansen` | |
| | At every best answer the share of those left that fails of a cause at a failure age is `d_jk / r_j`. | `best_cause_shares` | |
| **Theorem 9**, windows | If every closed set of points of the supports that is not empty meets every window, there is a best answer among all distributions. | `exists_windowBest` | `Windows.lean` |
| | The masses with the sum 1 and a likelihood of `d > 0` or more are then a closed and bounded set, on which every window has a mass above some number above 0. | `level_compact` | |
| **Theorem 10**, late entry | With windows that run on without an end there is no best answer exactly if some gap lies in a support that is wholly before another support. | `late_no_best_iff` | `WindowsOneSided.lean` |
| | If there are gaps, and none of that kind, there are two best answers, with all their mass in the supports, that differ in the chance to live to the entry of some row. | `late_not_unique` | |
| **Theorem 11**, exact failures | There is a best answer exactly if in every block every closed set of failures that is not empty meets every window of the block. | `exact_windowBest_iff` | `ExactWindows.lean` |
| | Of the best answers with all their mass at the failures there is only one exactly if there is one block; in a block any two are in proportion. | `exact_unique_iff`, `exact_proportional` | |
| **Theorem 27**, a piece that costs nothing | Its condition leaves no best answer. | `no_windowBest_of_free` | `Windows.lean` |
| **Theorem 28 (i)**, the test | For runs: the condition of Theorem 9 holds exactly if there is no stable run. | `closed_iff_no_stable` | `WindowBlocks.lean` |
| **Theorem 28 (ii)**, blocks | There is a best answer exactly if each block, with its own rows, has one; with two blocks or more there are two best answers, with all their mass in the supports, that differ in the chance of a support. | `windowBest_iff_blocks`, `not_unique_of_blocks` | |
| **Theorem 18**, panel counts | There is always a best mean function; from anything less likely than another every step towards that one gains; with no events 0 is a best one. | `exists_panelBest`, `panel_no_lower_peak`, `zero_panelBest` | `PanelCounts.lean` |
| **Theorem 19**, the ceiling | From any fit, for every mean function; and with `a = 1` a fit that passes, and expects as many events as there were, is a best one. | `panel_ceiling`, `panel_best_of_gain` | |
| **Theorem 21** | For the pseudo-likelihood the isotonic regression of the mean counts is a best mean function. | `isotonic_panelBest` | |
| **Theorem 33**, balance | Of the cumulative hazards that rise at the failure ages alone, Nelson and Aalen's is the only one that expects, up to every failure age, as many failures as were seen. | `nelson_aalen_balance` | `NelsonAalen.lean` |
| **Theorem 34**, the Poisson form | Of all cumulative hazards, any finite measures, it makes the Poisson form of the likelihood highest; any other that is as high has the same steps at the failure ages. | `nelson_aalen_poisson`, `poisson_shares` | |
| **Theorem 35**, order | Kaplan-Meier's curve is nowhere above Fleming-Harrington's, nor that above Nelson-Aalen's; without ties the last two are the same; and how far apart the first and the last can be. | `km_le_fh`, `fh_le_na`, `fh_eq_na`, `na_sub_km_le` | |
| **Theorem 36**, ties | Nelson and Aalen's steps for tied failures pulled apart, in any order, add to Fleming and Harrington's step. | `fleming_harrington_pulled_apart` | |
| **Theorem 37 (a)**, averages | Where failures happen at set times, Nelson and Aalen's sum is on average the sum of the chances to fail, each times the chance that somebody is at risk. | `nelson_aalen_mean`, `nelson_aalen_mean_sum` | `HazardAverages.lean` |
| **Theorem 37 (b)** | Where ties come from rounding, Fleming and Harrington's is on average the cumulative hazard, less the integral of the chance that nobody is left; and Nelson and Aalen's step is too low. | `fleming_harrington_mean`, `fleming_harrington_mean_less`, `fleming_harrington_mean_sum`, `rounded_nelson_aalen_low` | |
| **Theorem 39**, what singles out Fleming-Harrington | Its step is the only one that is `1 / r` for one failure and stays the same in all if one of the tied failures is put just before the others. | `fh_step_only` | `FlemingHarrington.lean` |
| "Recording ages more coarsely" | If all failures from one age to another are recorded at the later one, and no unit enters or is last seen running in between, the curve is from there on what it was. | `fh_recorded_more_coarsely` | |
| **Theorem 40**, never 0 | With `n` units that enter at `m` different ages the curve is at least `exp(-m (1 + 1/2 + ... + 1/n))`, and so at least `1 / (e n)^m`; and at least `exp(-D)` with `D` failures. | `fh_above_zero`, `fh_above_zero_plain`, `fh_above_failures` | |
| **Theorem 41**, more units | With every number at risk going to infinity in probability, Kaplan-Meier's and Fleming-Harrington's reliability go to the true one, ties or not; Nelson-Aalen's goes to a larger one, if anything can fail. | `reliability_limits`, `nelson_aalen_limit_larger` | |

**What these theorems do not cover.** Theorem 6: the sentence on where mass may lie between the failure ages and after the last age, beyond what `best_shares` says; and the arithmetic of a computer. The rows are those of `KaplanMeier.fit(x, c, n, tl)` with
`c = 0` or `1`: a unit is at risk at `t` if its entry is before `t` and its age is `t` or later. That count, the estimate and SurPyval's `sf` agree on 300 random samples, a check of the definitions and no part of a proof.

Lemma 1 and Theorems 1 to 5: the rows are any sets that can be measured, in any space, so points, ranges, rectangles, and pairs of an age and a cause, but no truncation. `n_i > 0`, and no row's set is empty where the theorem says so. `em_rate_equal` asks for a
rival that gives every row a chance; any other has the likelihood 0. The page's example of masses that are not determined, and the package's tests of when to stop, are not in Lean. A fit of the package is on finitely many ages, and these theorems hold for whatever masses it has; that it has the largest `G` right is arithmetic of a computer.

Theorems 9 to 11, 27 and 28: the supports and windows are any sets that can be measured, in any space, with each support in its window, and a rival is any distribution under which every row could have been seen. The page's pieces are not in the statements but in `level_compact`: there they are any finite set, and the
condition is on every set of them. In Theorem 11 each failure is at a known point, so the page's "support that is one piece" is a point. That a best answer has free mass at points that no window holds is why the uniqueness is said of the mass at the failures.
In Theorem 10 the points are in any order whose half-lines can be measured, and a gap is a point and not a piece; windows with an end and no start are the same with the order turned round. Blocks are said of rows, two rows being linked if their windows share a point of some support. Not in Lean: Theorem 12 (leaving out rows
and pieces), Theorem 13 (its two sets of counts), Theorems 14 to 17, 26 and 29 to 32, and the search for a stable run, which is a program.

As a check of the definitions, and no part of a proof: written out in full on 6000 random sets of up to 5 rows on up to 7 pieces, a third of them with late entry and a third with exact failures, they say the same as the package's `npmle_existence` wherever that comes to a verdict that they cover.

Theorems 33 to 37 are on the page from its version with those numbers on. In Theorem 37 "given how many are at risk, the number that fail is binomial" is the hypothesis `BinomialGiven`; that independent lives with that hazard give it, if nobody is withdrawn by a rule that looks ahead, is not in Lean. The page's table
with 12 units is worked out by a computer. `PulledApart` says what pulling apart may change; that any ties can be pulled apart so is plain, and not in Lean. Theorem 38 (the mean of the cumulative hazard at the `i`-th failure) is not in Lean.
In `nelson_aalen_poisson` a hazard is a finite measure: a hazard with no end to it is covered by cutting it off after the last age seen; that step is not in Lean.

Theorems 39 to 41: in Theorem 39 the number at risk `r` is whole; on the page it may be other than whole, as running units can have weights. What the page says besides of the steps of Kaplan and Meier and of Nelson and Aalen, and that coarser ages leave Kaplan and Meier's curve as it was too, are not in Lean. In Theorem 40 every row is one unit (`n = 1`), and that two of its bounds are reached is not in Lean. In Theorem 41 the estimates are
written with the numbers at risk and of failures at each time, not from rows; each sample size can have a probability space of its own; and `BinomialGiven` is the hypothesis, as in Theorem 37. Theorem 42 (the squared error where every unit is followed to its failure) is not in Lean.

Theorem 7: each failure has one known cause and is at a known age. Theorem 8 (several states) is not in Lean.

Theorems 18, 19 and 21: the definitions are in `PanelData.lean`, another short file to compare with the page. A rival is any function that is 0 at time 0 and never falls. The two likelihoods of the page are two ways to make the rows, as that file says, and
each row has its Poisson chance, with the factor that the page leaves out as a constant. Not in Lean: the last remark after Theorem 19 beyond `panel_best_of_gain` (that every best answer has `G ≤ R`), that with no events every best mean function is 0 up to the last inspection (`zero_panelBest` says that 0 is a best one), Theorem 20, and in Theorem 21 that pooling gives the isotonic regression, in finitely many steps. `isotonic_panelBest` asks for a regression that is 0 at time 0 and never falls; that there is one is plain, as mean counts are not below 0, and not in Lean. The regression there is
over the rows; to put the rows of one time together, with the sum of their events over the sum of their weights, changes the sum of squares by a constant.

As checks of the definitions, and no part of a proof: on 150 random samples with causes and late entry the incidences agree with `CompetingRisks` to 1.1e-16. On 60 random samples of panel counts, by both likelihoods, `PanelCountMCF` has `G - R` at most 5e-8 and expects as many events as there were to 1e-7. On 60 samples of ranges
`Turnbull` with `turnbull_estimator="Kaplan-Meier"` has `G - N` at most 4e-10.

## What the ceiling in SurPyval rests on

Each step of `surpyval/univariate/parametric/fitters/_curve_ceiling.py` for a Weibull, and its theorem. Whoever changes the one should look at the other. `b` is the
shape and `log k` the log of the hazard at the log age 0. (The code moves and scales the log ages first. That is a Weibull again, on the scaled rows, and adds a constant.)

| In the code | What it uses | Theorem |
| --- | --- | --- |
| `_value` | the log-likelihood in `b` and `k` | `Row.valueAt_eq` |
| `over_strips`: `slope`; `_second`: `whole`, `cross`; `_aside` | the slopes `D`, `D'`, `S'`, `S` | `Row.hasDeriv_valueAt`, `Row.hasDeriv_alongLine`, `Row.hasDeriv_inRate`, `Row.hasDeriv_rate` |
| `over_strips` | `V + R + G` is a ceiling over a strip | `ceiling_over_strip` |
| `over_strips`: `z`, `off` | the log of a hazard, and `S`, from the middle of the strip | `log_haz_from_middle`, `inRate_from_middle` |
| `_strips` | the mean of a stretch rises with `b` and its variance falls: their ranges are those of the ends | `ageMean_mono`, `ageVar_anti` |
| `_known_at` | the size of a stretch, its mean and its variance; a variance is at most a twelfth of the length squared | `log_haz_parts`, `log_haz_start`, `hasDeriv_hazSize`, `ageMean_start`, `ageVar_eq`, `ageVar_start`, `ageVar_le` |
| `_highest` | the rise on either side of the middle | `side_ceiling` |
| `_better` | what a better `k` adds | `gain_any`, `gain_falling` |
| `_bend_in_k` | the least bend in `k` | `leastBend_le`, `mostChi_ge` |
| `_eta` | `η` and `1 - v - η` fall; `η (1 - v - η)` is at most `v η` in size, which falls from 2 on | `etaOf_anti`, `restOf_anti`, `etaRest_le`, `z_etaOf_anti` |
| `_chi` | `χ` rises, `χ(v) / v^2` falls, and `v^2 / 12 - v^4 / 240 ≤ χ(v) ≤ v^2 / 12` | `chiOf_mono`, `chiSq_anti`, `chiOf_ge`, `chiOf_le` |
| `_below` | a ceiling for all shapes up to `v`, with hazards that go to 0 or have no limit | `ceiling_small_shapes` |
| `_below`: `plain` | the size of a stretch near the shape 0 | `hazSize_ge`, `hazSize_le`, `hazSize_start` |
| `_most_at_0` | in a window with an end `k` cancels, but for shares near 1 that fall | `log_chance_ratio`, `exact_chance_ratio`, `shareOf_anti` |
| `_worse_rows` | without known ages, the ceiling of other rows at `B` holds from `B` on | `ceiling_from_worse_rows` |
| `_above` | with known ages, two closed bounds | `ceiling_large_shapes` |
| `prove` | two ends and the strips between them leave no shape out | `walk_covers` |

## What the count of the peaks in SurPyval rests on

Each hypothesis of `peaks_counted_page`, and the function of `surpyval/univariate/parametric/fitters/_curve_count.py` that establishes it. The code was read beside the theorem and tried on built data; that is not a proof of the code. Where a hypothesis cannot be shown the function `count` gives no
number and says why, and the answer to a user stays "at least" what the search found. `b` is the shape on the scaled log ages. *Ranges* are those of `surpyval/utils/enclosures.py`, rounded outwards. *Margin*: plain numbers, called below 0 only by `1e-9` of the size of all their terms.

| Hypothesis | In the code | How | If it fails |
| --- | --- | --- | --- |
| `Row.Legal`: the ages of a row are in its window, and `x > l` for a known age | `SurpyvalData` refuses other ages; `curve_of` gives no curve for a known age at the start of its window | comparisons of the ages. **Not for a GumbelLEV:** its ages are turned round, so a known age at the *end* of its window is one at the start, and is not refused | no curve, so no count |
| `Row.Says` for some row | `rows_of` | keeps only rows that say something, with a weight above 0 | no curve |
| the family | `count`, `FAMILIES` | Weibull, and by the scale Gumbel; GumbelLEV as above | "no count is known for this family" |
| `near`, `hR`, `small` (Theorem 17) | `none_below` | the five kinds term by term, `most` for `oneMost`; margin | the start is halved 60 times, then "slopes close to 0 are not ruled out" |
| the same, where **every window starts after 0** | `_first`: the first strip starts at `b = 0` | on the page in one paragraph after Theorem 17; **not in Lean**, whose shapes are above 0 | |
| `EndsAt`: `P`, `T`, `g` | `none_above`, `_hardly_any_hazard` (`T`) | the largest and least of the ages. `T` leaves out known ages, which are at most `P` for a legal row | |
| `SteepEnough.after` | `none_above`, `after` | margin | the end is moved out 40 times, then "large slopes are not ruled out" |
| `SteepEnough.a` | `_from_the_last_age`, `_early_and_shut` | `most` for `levelMost`, `_over` for `tailOf`; margin | the same |
| `SteepEnough.b` | `_hardly_any_hazard` | its two halves in turn; margin | the same |
| `hn`, `order`; the strips leave nothing out | `count`: `edges`, `cut` | neighbours share an edge as the same number, and a strip that is cut gives two that do | |
| `StripData.small` (`s`) | `slopes_over`: `off` | ranges: the slope at the middle, and how it moves along the line | the strip is cut |
| `StripData.steep`, `below`, `delta` (`μ`, `f`, `δ`) | `_nearness`, `_bend_in_k` | ranges, with `f` at most 0.9 and `1.001 δ ≤ f`; the count `alone` is in plain numbers, exact for whole counts | the strip is cut |
| `StripData.rangeQ`, `rangeC` | `slopes_over`: `whole`, `cross`; `_second` | ranges over the strip and all rates within `δ` | the strip is cut |
| `SecondKind`: `¬InSlopes … 0` | `slopes_over`: `first`; `count`: `free` | ranges | the strip is cut |
| `ThirdKind`: `¬InBends … 0` | `slopes_over`: `second`; `count`: `one` | ranges | the strip is cut |
| `EndKind`, `L`, `R` | `count`: `first`, `last`, `known`, `top` | `slopes_over` for the one shape, with a line of its own | the strip is cut |
| `FirstKind` by `first_by_start` | `next_to_no_rate`: `none`, called only if `shut` | ranges | the strip is cut |
| `FirstKind` by `first_by_rate` | `next_to_no_rate`: `beyond`, `inside` | ranges; one `τ` for a strip | the strip is cut |

A strip that is cut for too long ends the count: "a strip could not be settled", or "the count takes too much work".

Outside the theorem, at the version that was read:

- **A GumbelLEV with a known age at the end of its window.** Theorem 16 does not hold for `T` as the code takes it. For failures at -0.5 (1,000, in the data because they came by -0.5) units still running at -0.0195 (2,046), units found failed by 0 (119,808), and units still running at 0.5, in the data because they were running at 0 (1,056), `none_above` says that
  there is no level point from `b = 196` on. There is a peak near 206.
- The ages: their logs, scaled and rounded, are taken for the data.
- Whether the peaks that a fit *lists* are those that were counted. The theorem gives the number alone.

## Page by page

The tables of the pages that were put into Lean one by one, each from its note. *What is left out* is empty where the Lean
theorem says the whole of what the page says.

<!-- The tables of the notes begin here (put_together.py) -->

### aalen_weights

What was tried and found: [`notes/aalen_weights.md`](notes/aalen_weights.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1, the two parts | V is the squares at each time and the products of two times | any, ties and penalty too | `aalen_two_parts` | AalenWeightsAlgebra |  |
| Theorem 1, the mean of part (2) | It is 0 where the model holds for every unit and there is no penalty | units at risk as they come; covariates and weights known just before each time | `aalen_cross_mean` | AalenWeightsCross |  |
| Theorem 2 (a) | The residuals when one unit fails alone | any, penalty too | `aalen_alone` | AalenWeightsAlgebra |  |
| Theorem 2 (b) | The leverage is above 0 and at most 1, and 1 exactly if no other unit tells of the covariates; then the time adds nothing | any without a penalty | `aalen_last_of_its_kind` | AalenWeightsAlgebra |  |
| Theorem 2 (c) | Units that fail together and are told from all survivors leave no residual | any without a penalty | `aalen_all_of_a_kind` | AalenWeightsAlgebra |  |
| Theorem 2 (d) | What a group of units alike keeps: 1 - 1/m, or 2 / (1 + ω)² of two | any without a penalty | `aalen_equal_group`, `aalen_two_alike`; for any weights `aalen_group` | AalenWeightsAlgebra |  |
| Theorem 3 | The mean square of B - B* is the mean of the counts | as above, with bounded g; any penalty | `aalen_mean` | AalenWeightsModel |  |
| Theorem 3, the parts | The same for the failures set aside and for the others; the two add up | as above | `aalen_mean_parts` | AalenWeightsModel |  |
| Theorem 3, the parenthesis | dB* = b ds where the model holds, without a penalty, as long as the fit goes on | as above | `aalen_target` | AalenWeightsModel |  |
| Theorem 4 (a) | No direction has a negative variance | any; with ties for the package's own rule | `aalen_variance_nonneg`, `aalen_package_nonneg` | AalenWeightsAlgebra, AalenWeightsTies |  |
| Theorem 4 (b) | It is V up to the first failure set aside | the same | `aalen_variance_eq_robust`, `aalen_package_eq_robust` | the same |  |
| Theorem 4 (c) | It does not change with the scale of the weights and the penalty | the same | `aalen_variance_scaled`, `aalen_package_scaled` | the same |  |
| Theorem 4 (d) | A failure set aside adds g g', that of a fit without weights if all are 1 | one failure at the time | `aalen_variance_grows` | AalenWeightsAlgebra |  |
| Theorem 5 (a) | The mean square error of the weighted Kaplan-Meier curve | hazards bounded; any entries, causes and weights known just before each time | `kaplan_meier_mean_square` | AalenWeightsKaplanMeier |  |
| Theorem 5 (b) | The three terms, and Greenwood's against the fall of log S | 0 < h < 1 | `greenwood_between` | AalenWeightsTerms |  |
| Theorem 5 (c) | What the squares of the influences keep of Greenwood's term | one failure, somebody left | `greenwood_share` | AalenWeightsTerms |  |
| Theorem 6 | The mean square error of the weighted incidences | one hazard of each cause for all; somebody at risk up to t | `incidence_mean_square` | AalenWeightsIncidence |  |
| Nelson-Aalen (text) | A failure keeps (1 - h)² (1 + κ), κ at most 1 | one failure, somebody left | `nelson_aalen_share` | AalenWeightsTerms |  |

### additive_distributional

What was tried and found: [`notes/additive_distributional.md`](notes/additive_distributional.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The table of the laws | The facts of `G` and `g` that the proofs use. | Weibull, Gumbel, LogLogistic, Logistic, LogNormal, Normal | `Law.facts_logistic`, `Law.facts_normal`, `Law.g_pos`, `Law.g_mono` | `AdditiveLaws` |  |
| Theorem A1 | If the late units can be cancelled and some coefficients add to every failure before `A` and take from none, the log-likelihood has no upper limit. | Failures and units still running; late ages below `e A` for a LogLogistic and `e² A` for a LogNormal | `additive_no_limit` | `AdditiveNoLimit` |  |
| Theorem A2 | The same if some failures lose, but the late failures gain at least as much. | The same; Weibull and Gumbel | `additive_no_limit_paired` | `AdditiveNoLimit` |  |
| Lemma A1 | With a rising hazard the bound that Theorem A1 asks after `A` holds; the hazard of a log-concave density rises. | Any baseline | `additive_rising_after`, `additive_rising_logConcave` | `AdditiveMoreLaws` |  |
| More baselines | Theorem A1 for the other baselines: each has a path that gathers at any age `A > 0`. | A Gamma, a Beta (ages below 1), a BirnbaumSaunders, an InverseGaussian, a Gompertz, a GumbelLEV, an ExpoWeibull, a GeneralizedGamma and a GeneralizedF (late ages below `e A`) | `additive_no_limit_more`; `further_path`; any baseline with such a path: `additive_no_limit_path` | `AdditiveMoreNoLimit` and `AdditiveNoLimit`; with `AdditivePeaked` and `AdditiveMoreBaselines` for the first two and the InverseGaussian, `AdditiveMoreLaws` for the Gompertz and the GumbelLEV |  |
| More baselines | Theorem A2 for a Gompertz. | As in A2 | `additive_no_limit_paired_gompertz` | `AdditiveMoreNoLimit` |  |
| Theorem A3 | There is a highest point if one balance holds a failure and another is all later; for a Weibull or a Gumbel, if a unit of that is also seen as late as the last failure. | As in A1; the six laws, and a Gamma | `additive_best_exists`; `additive_gamma_best_exists` | `AdditiveBestExists` (step 1, 4 and 5: `AdditiveBalance`); `AdditiveGammaBest` (step 3: `AdditiveGamma`) |  |
| Theorem A4 | In groups, a Weibull and a Gumbel have a highest point if two units of group 0 failed at different ages and no other group was all seen at one age. | As in A1 | `additive_best_in_groups` | `AdditiveGroups` |  |
| Theorem A11 | Theorem A1 with units found failed, intervals and windows. | Every row, every window; the six laws; the nine of "More baselines", with ages above 0; and any baseline that gathers evenly, so for a GumbelLEV units seen at 0 too (`gumbelLEV_gathers`) | `additive_no_limit_laws`; `additive_no_limit_looked_more`; `additive_no_limit_looked` | `AdditiveIntervalsLaws`; `AdditiveMoreNoLimit`; `AdditiveIntervals` |  |
| Theorem A5 | An Exponential always has a best answer with `λ ≥ 0`, and a Rayleigh exactly if no coefficients take from every unit its age. Every peak is one. | Failures and units still running, watched from the start | `additive_exponential_best_exists`, `additive_rayleigh_best_iff`; peaks: `line_top_is_best` | `AdditiveLinesWords`, `AdditiveLinesBest` |  |
| Lemma A2 | In the support no unit's hazard over the time alive is below 0, and the log-likelihood is concave. | Every row without a window that ends | `lines_not_below`, `lines_concave` | `AdditiveLines`, `AdditiveLinesBest` |  |
| Theorem A12 | There is a best answer exactly if no change that can be made for ever costs no unit anything and makes some failure likelier. Every peak is a best answer, and all give each failure the same hazard. | The same; any parameters held | `additive_line_best_iff`, `line_top_is_best`, `line_best_same` | `AdditiveLinesBest` |  |
| Theorem A13 | The same in words: (a) for an Exponential, (b) for a Rayleigh, (c) when every best answer has `λ > 0`. | The same, nothing held | `additive_exponential_none_iff`, `additive_exponential_best_if_watched`; `additive_rayleigh_best_if`; `line_best_is_member` | `AdditiveLinesWords` |  |
| Theorem A14 | Points, slopes and weights that are level give a number by which no member is higher than the fit. | As in A12 | `line_gap` | `AdditiveLinesGap` |  |
| Below A14 | Weights that solve the level equations nearly have some next to them that solve them. | Any matrices | `level_near` | `AdditiveLinesGap` | That the estimate of the rounding is a bound (the page says that it is not). |
| Theorem A15 | With an Exponential baseline the log-likelihood is concave where every hazard is above 0. | Every row, every window | `window_exponential_concave`, `window_exponential_top` | `AdditiveWindows` |  |
| Theorem A16 | With groups there is a best answer with every hazard above 0 exactly if in each group some unit was seen alive for a time, and some unit whose window does not end is known to have failed or `M_g > 0`. Only one. | Every row, every window; covariates that name groups | `window_exponential_groups_iff`, `window_exponential_groups_one` | `AdditiveWindows` |  |
| Theorem A6 | Numbers that balance give a ceiling over all coefficients, at every baseline. It touches. | As in A1; any baseline | `additive_ceiling`, `ceiling_touches` | `AdditiveCeiling` |  |
| Theorem A7 | Over a box of places and spreads that ceiling is at most the largest of four numbers. | The same; the six laws | `additive_ceiling_box` | `AdditiveCeiling` |  |
| Theorem A8 | Far off: (1) a ceiling for all `a ≤ A`; (2) and (3) from `A` on the ceiling falls. | The same | `additive_ceiling_left`; `additive_ceiling_right_exp`; `additive_ceiling_right` | `AdditiveCeilingFar` |  |
| "What the code works out" | If both far regions and the boxes of a strip are done, no fit in it is above the level; numbers that balance nearly are as good as some that balance. | The same | `strip_nowhere_above`, `near_balance` | `AdditiveStrips` | The rounding of the sums |
| Theorem A9 | If the strips cover the spreads and their ends are below the fit there is a peak between, at most the level above it. | The same | `additive_peak_checked`, from the numbers of the code; `additive_peak_there`, from ceilings | `AdditiveStrips`; `AdditivePeak` | The rounding of the sums |
| Theorem A10 | Where the matrix of second derivatives is near minus the unit matrix all over a box there is exactly one point of slope 0, a peak, near the fit. | Any function | `additive_one_peak_in_box` | `AdditiveEnclosure` | That the ranges of `utils/enclosures.py` hold the values |
| Lemma E1 | At any coefficients an interval's part is concave in its rate and has one best rate, 0 exactly if its slope at 0 is not above 0. | All | `excess_rate_best` | `ExcessRates` |  |
| Theorem E2 | In a settled interval a rate of 0 is best at every coefficient; if all are settled, no excess anywhere is best. | All | `excess_settled`, `excess_settled_all` | `ExcessRates` |  |
| Theorem E3 | Without covariates there is a best answer, each interval's own; with one interval and groups there is one exactly if the slope is above 0 in every group or in none. | All | `excess_no_covariates`, `excess_groups_iff` | `ExcessNoBest` |  |
| Theorem E4 | Covariates that separate leave no best answer. | All | `excess_separated` | `ExcessNoBest` |  |
| Theorem E5 | `Q` is concave, not below the log-likelihood, and is it near the fit; so tangent planes are ceilings. | Every event outside the settled intervals has `p = 0` or `p D ≥ 1` | `excess_over_concave`, `excess_below_over`, `excess_over_is_it`, `excess_gap` | `ExcessConcave` |  |
| Theorem E6 | A ceiling over a range of coefficients, also as the code sums it; and how each upper limit is bounded. | One covariate | `excess_ceiling_range`, `excess_ceiling_range_sum`, `excess_limit_bound` | `ExcessCurve` |  |
| Theorem E7 | The two limits; a best answer if the curve is above both somewhere, none if it is below one everywhere. | One covariate | `excess_limits`, `excess_best_if_above`, `excess_none_if_below` | `ExcessLimits` |  |
| Theorem E8 | Far off: a ceiling, and when the curve is not above its limit. | One covariate; the other side is `flip D` | `excess_far_ceiling`, `excess_far_below` | `ExcessLimits` |  |
| Theorem D1 | With groups the log-likelihood is a product of one to a group, and an answer is best exactly if it is best in each. | Failures, units still running and found failed; the seven laws of a place and a spread | `spread_groups`, `spread_groups_best_iff` | `SpreadModel` |  |
| Theorem D2 | There is a best answer if for no direction a place goes through all failures on its upper side. With the spread's coefficients given there is one peak. | The same; a covariate on the spread at least | `spread_best_exists`, `spread_one_peak` | `SpreadBest` |  |
| Theorem D3 | There is no upper limit if some direction has all its failures at one place. | The same | `spread_no_limit` | `SpreadModel` |  |
| Theorem D4 | A ceiling at every value of the spread's coefficients. | The same | `spread_ceiling` | `SpreadCeiling` |  |
| Theorem D5 | Over a box it is at most its largest value at the corners. | The same | `spread_ceiling_box` | `SpreadCeiling` |  |
| Theorem D6 | The same for a Normal and a LogNormal, from sums of squares. | Failures alone | `spread_normal_box`, `spread_normal_curve` | `SpreadNormal` |  |
| "The fit in hand" of `Distributional` | Far off there is a ceiling that falls; if the boxes and the faces of the cube of directions are done with a level, no answer is above it. | As in D2 | `spread_far`, `spread_falls`, `spread_normal_far`; `spread_verified`, `spread_exists_checked` | `SpreadCovered`, `SpreadNormal` | The rounding; that numbers `q` level but for a rounding cost no more than the code counts; that a search for `ψ` found the top |
| Theorem L1 | A ceiling at every `t`. | Failures, units still running and found failed; one stress; the seven laws, `b` searched or 1 | `stress_ceiling`, `stress_ceiling_held` | `StressLine` |  |
| Theorem L2 | Over a range of `t`, also up to 0 and 1. | The same | `stress_range`, `stress_range_low`, `stress_range_high` | `StressLine` |  |
| Theorem L3 | There is a best answer if the ceilings at the two ends are below some answer, and ranges with `K > 0` cover the rest. | The same | `stress_best_from_ceilings` | `StressBest` |  |
| Theorem L4 | There is one if the data hold the line at both ends, and no line goes through every failure. | The same | `stress_best_from_data` | `StressBest` |  |
| "The fit in hand" of `AcceleratedLife` | If every range is done with a level, no answer is above it. | The same | `stress_verified`, `stress_exists_checked` | `StressCovered` | The rounding; the same of `s` that are level but for a rounding |

### additive_weibull

What was tried and found: [`notes/additive_weibull.md`](notes/additive_weibull.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | At one shape the support is convex and the log-likelihood concave | any, late entry too | `fixed_shape_concave` | `AdditiveWeibullCeiling.lean` |  |
| Theorem 1 | Multipliers that balance give a ceiling at a shape | no late entry | `weibull_multipliers`, `gompertz_multipliers` | `AdditiveWeibullCeiling.lean` |  |
| Theorem 2 | The multipliers can be moved to balance, and are a ceiling over a range of shapes | any | `moved_multipliers`, `range_ceiling` | `AdditiveWeibullCeiling.lean` | The rounding |
| Theorem 3 | A Weibull's ceiling for large shapes | no late entry | `weibull_far_up_from_zero` | `AdditiveWeibullFar.lean` |  |
| Theorem 4 | One set of multipliers for all shapes next to 0 | any | `weibull_next_to_zero` | `AdditiveWeibullCeiling.lean` |  |
| Theorem 5 | A Weibull has a highest point | no late entry; the balances of the page | `weibull_highest_from_zero` | `AdditiveWeibullHighest.lean` |  |
| Theorem 6, Theorem 10, Theorem 17 | No member is more than the reported gap above the fit | as the code covers them | `weibull_fit_in_hand`, `gompertz_fit_in_hand`, `weibull_late_fit_in_hand` | `AdditiveWeibullCeiling.lean` | See below |
| Theorem 7 | The log-likelihood can have two peaks | five rows | `additive_two_peaks` | `AdditiveWeibullExamples.lean` | Where the peaks are |
| Theorem 8 | A Gompertz's ceiling, rising far up | no late entry | `gompertz_far_up_from_zero` | `AdditiveWeibullFar.lean` |  |
| Theorem 9 | The same, falling far down | no late entry | `gompertz_far_down_from_zero` | `AdditiveWeibullFar.lean` |  |
| Theorem 10 | A Gompertz has a highest point | no late entry | `gompertz_highest_from_zero` | `AdditiveWeibullHighest.lean` |  |
| Lemma 2 | What the time watched costs is not below 0 on the support | any | `additive_loss_nonneg` | `AdditiveWeibullData.lean` |  |
| Theorem 11 | Theorem 1 with late entry | any | `multipliers_ceiling` | `AdditiveWeibullCeiling.lean` |  |
| Theorem 12 | Theorems 3 and 8 with late entry | any | `weibull_far_up`, `gompertz_far_up`, `gompertz_far_up_last_from_zero` | `AdditiveWeibullFar.lean` |  |
| Theorem 13 | A Gompertz falling far down, with late entry | any | `gompertz_far_down`, `gompertz_far_down_exists` | `AdditiveWeibullFar.lean` |  |
| Theorem 14 (a) | Next to the shape 0 the log-likelihood falls without limit | some unit watched from 0 | `weibull_near_zero_low` | `AdditiveWeibullHighest.lean` |  |
| Theorem 14 (b) | It has the upper limit `ℓ*`, which is reached at some `v > 0`; no member is `v / x` | every unit entered late | `weibull_near_zero_limit`, `weibull_not_reciprocal` | `AdditiveWeibullNearZero.lean` |  |
| Theorem 15 (a) | A Gompertz has a highest point | any | `gompertz_highest` | `AdditiveWeibullHighest.lean` |  |
| Theorem 15 (b) | A Weibull has one | some unit watched from 0 | `weibull_highest` | `AdditiveWeibullHighest.lean` |  |
| Theorem 15 (c) | It has one if and only if some member is at `ℓ*` or above | every unit entered late | `weibull_highest_late` | `AdditiveWeibullNearZero.lean` |  |
| The example after it | No highest point; one if a late unit was watched from 0 | four rows | `additive_no_highest` | `AdditiveWeibullExamples.lean` |  |
| Theorem 16 (a) | Failures at one age and nobody seen later: no upper limit | any entries | `one_age_no_limit` | `AdditiveWeibullHighest.lean` |  |
| Theorem 16 (b) | With units seen later Theorem 15 decides | as there | `one_age_highest` | `AdditiveWeibullHighest.lean` |  |
| The example after it | With the entry at 0.01 there is a highest point | four rows | `additive_entry_matters` | `AdditiveWeibullExamples.lean` |  |

### counts

What was tried and found: [`notes/counts.md`](notes/counts.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | There is a best answer exactly if some member is at least as likely as every edge law. | any function on any set of parameters; laws of a count | `edges_best_iff`, `law_edges_best_iff` | `CountsEdges`, `CountsNegBinExists` |  |
| Lemma 2 | A climb that starts above the edges gathers only where the slope is 0, and converges if there is one such point as high as the start. | any function with a continuous slope | `climb_gathers`, `climb_converges` | `CountsEdges` |  |
| Lemma 3 | Given that a count is in a range its variance is at most what it was, where `f(y + 1) / f(y)` does not rise; and less where it falls strictly and the range leaves something out. | any masses on whole numbers with a finite variance | `var_le`, `var_lt` | `CountsVariances` |  |
| Theorem 1 (a) | If no row starts late, the mean 0, or `p = 1`, makes the data certain, and nothing else does. | any rows | `poisson_all_zero`, `geometric_all_zero` | `CountsPoissonGeometric` |  |
| Theorem 1 (b) | If no row ends there is no best answer. | any rows | `poisson_none`, `geometric_none` | `CountsPoissonGeometric` |  |
| Theorem 1 (c) | Else there is exactly one, inside the range; only there the slope is 0; no other top. | any rows | `poisson_one_best`, `geometric_one_best` | `CountsPoissonGeometric` |  |
| after Theorem 1 | The best mean of a Poisson is that of the counts; the best `p` of a Geometric is failures over failures and trials survived. | counts seen exactly; for the Geometric units still running too | `poisson_mean`, `geometric_share` | `CountsPoissonGeometric` | The ceiling for other rows (Theorems 5 and 6 of the first page). |
| Theorem 2 | With flat data at two counts or more no NegativeBinomial and no BetaGeometric is best; at one count a whole curve is. | units found failed or still running, both kinds | `flat_negBin_none`, `flat_betaGeo_none`, `one_cut_negBin`, `one_cut_betaGeo` | `CountsFlat` |  |
| Theorem 3 (a) | If no row starts late, or no row ends, there is no best NegativeBinomial. | any rows | `negBin_none_certain` | `CountsNegBinExists` |  |
| Theorem 3 (b) | Else there is one exactly if some member is at least as likely as every Poisson and, where no row both starts late and ends, as every `N_w`. | any rows | `negBin_best_iff` | `CountsNegBinExists` |  |
| Theorem 4 | There is a best NegativeBinomial exactly if the variance is above the mean. | counts seen exactly | `negBin_seen_iff` | `CountsNegBinSeen` |  |
| Theorem 5 | At a given `r` the log-likelihood is strictly concave in `log(q / p)`, with one highest point, one point of slope 0, and no other top. | any rows, one that ends and one that starts late | `negBin_concave_at_size`, `negBin_one_best_at_size` | `CountsPoisson` |  |
| Theorem 5a | Under the page's hypothesis on the mean and the excess there is exactly one point at which both slopes are 0, the best answer, and no other top. | counts seen exactly, variance above the mean | `negBin_one_peak`, `covered_of_half` | `CountsNegBinOnePeak` |  |
| Theorem 6 (a) | Without late entry there is no best BetaGeometric if no row ends, or if none starts late. | any rows | `betaGeo_none_certain` | `CountsBetaExists` |  |
| Theorem 6 (b) | There is one exactly if some member is at least as likely as every Geometric and, where no row that ends has `s ≥ 1`, as every `N_w`. | any rows with late entry, one that ends, and one from the start that passed its first trial | `betaGeo_best_iff` | `CountsBetaExists` | The Geometric with `p = 1` and `N_0`, `N_1`, under which the data are impossible. |
| Theorem 7 | There is a best BetaGeometric if the variance is above `m (m + 1)`. | counts seen exactly, not all 0 | `betaGeo_seen` | `CountsBetaExists` |  |
| Theorem 8 | At a given `theta` the log-likelihood is strictly concave in `pi`, with one highest point and no other top. | as in Theorem 6 (b) | `betaGeo_concave_at_theta`, `betaGeo_one_best_at_theta` | `CountsBetaPeak` |  |
| Theorem 9 | There is a best law with `k + 1` stages exactly if some such law is at least as likely as every law with `k`. | failures at known ages and in ranges, units still running; one that failed | `stages_best_iff` | `CountsStagesExist` |  |
| Theorem 10 | With two stages there is always a best law. | failures at known ages and units still running, at least one a failure | `two_stages_best` | `CountsTwoStagesBest` |  |
| the formulas for two stages | The page's density and chance to outlive, with the rates `u (1 + c)` and `u (1 - c)`. |  | `two_failBy`, `two_density` | `CountsTwoStages` |  |
| Theorem 11 | At a given `c` the log-likelihood is strictly concave in `log u`, with one highest point and no other top. | as in Theorem 9, and some row that does not allow a failure right after age 0 | `two_stages_concave`, `two_stages_one_best` | `CountsTwoStagesPeak` |  |
| Theorem 12 | Two equal stages are a point of slope 0; a peak if the variance is below half the square of the mean, and not a top if above; and seven failures at 1 with eleven at 11 have two peaks. | failures at known ages | `equal_stages_flat`, `equal_stages_peak`, `equal_stages_no_peak`, `two_peaks` | `CountsTwoPeaks` | The two log-likelihoods of the example, -55.29 and -53.31. |
| after Theorem 12 | The law with `-c` is that with `c`, so at equal stages the slope in `c` is 0 at every `u`: a climb from there never leaves them. | any rows | `equal_stages_stay` | `CountsTwoPeaks` |  |
| Theorem 13 | The likelihood for a life rounded up is that of the life itself with each count read as a range. | any rows, in any windows | `rounded_share`, `rounded_lik` | `CountsRounded` |  |
| after Theorem 13 | `Discretize` of an Exponential is the Geometric with `p = 1 - exp (-l)`; with no row that starts late it has no best answer. | any rows | `rounded_exponential`, `rounded_exponential_none` | `CountsRounded` |  |
| Theorem 14 | `Discretize(Rayleigh)` has a best answer exactly if some row ends and some starts late; it is the only one, and the only point of slope 0. | any rows | `rounded_rayleigh_best_iff`, `rounded_rayleigh_one_best` | `CountsRounded` |  |
| Theorem 15 | If the second derivative in `x` is at least `-K`, the highest over `s` is at most its chord and `K w² λ (1 - λ) / 2`, which has the page's highest point. | any function | `below_chord`, `chord_ceiling` | `CountsChord` |  |
| Lemma 4 | A concave function is at most its value at `s₀` and its slope there times the way to a point where the slope has the other sign. | any concave function | `best_from_above` | `CountsChord` |  |
| Lemma 5 | The log of a sum or an integral bends by at least the weighted mean of what the logs of its parts do. | any positive functions; for the integral, where slopes may be taken under it | `log_sum_bend`, `log_integral_bend` | `CountsChord` |  |
| Theorem 15a | If the ceiling over each range of a cover of `0 ≤ θ ≤ 1` and of `r' ≤ r ≤ 1` is at most `l₀ + δ`, and the bound near `r = 0` is below `l₀` at `r'`, a member at `l₀` above every Poisson shows that there is a best NegativeBinomial and that none is above `l₀ + δ`. | any rows, one that ends and one that starts late | `negBin_verified` | `CountsCeilingNegBin` |  |
| Theorem 15a, (i) | On a range of `θ` in `[0, 1]`, at a mean between two limits, the log-likelihood bends down by at most the page's `K`. | any rows | `theta_convex`, with `thetaBend` for `K` | `CountsThetaBend`, `CountsSoft` |  |
| Theorem 15a, the best `m` | The page's two limits hold every best mean, and so do the narrower ones over a short range. | as in Theorem 15a | `best_mean_between`, `best_mean_below`, `best_mean_above` | `CountsCeilingNegBin`, `CountsBestMean` |  |
| Theorem 15a, (ii) | On a range of `r`, at a given `p`, it bends down by at most the page's `K`. | any rows | `size_convex`, with `sizeBend` for `K` | `CountsNearZero` |  |
| Theorem 15a, (iii) | No member with a size up to `r' ≤ 1` is above the page's bound at `r'`; and the bound comes under a member at some `r'` if some row starts late and ends, and else if the member is above every `N_w`. | any rows | `below_nearBound`, `nearBound_reached`, with `nearBound` | `CountsNearZero` |  |

### counts_15bc

What was tried and found: [`notes/counts_15bc.md`](notes/counts_15bc.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 15c | If the ceilings on ranges of `c` from 0 to `c*` are at most `l₀ + δ`, there is a best law with two stages, and none is above that. | as in Theorem 9: failures at known ages and in ranges, units still running; one that failed, and a row that does not allow a failure right after age 0 | `two_stages_ceiling` | `CountsCeilingStages` | see below |
| Theorem 15c, one range | Between `x₀` and `x₁` the log-likelihood is at most the ceiling of Theorem 15 with the page's `K`. | the same | `two_stages_range` | `CountsCeilingStages` |  |
| Theorem 15c, next to `c = 1` | The log-likelihood is at most that of the Exponential with the smaller rate, and `- N log (1 - ε)`. | the same | `two_stages_next_to_one` | `CountsCeilingStages` |  |
| Theorem 15b | The same for a BetaGeometric, with ranges of `θ` from 0 to 1 and of `φ = 1 / θ` from `φ*` to 1. | as in Theorem 6 (b): any rows with late entry, one that ends, and one from the start that passed its first trial | `betaGeo_ceiling` | `CountsCeilingBetaBest` | see below |
| Theorem 15b (i) and (ii) | On a range of `θ`, or of `φ`, the ceiling with the page's `K`. | the same | `betaGeo_theta_ceiling`, `betaGeo_phi_ceiling`; the bend of any row `betaGeo_row_bend` | `CountsCeilingBetaBest`, `CountsCeilingBeta` |  |
| Theorem 15b, *the best* `π` | A number at which the page's slope is at most 0 at the largest `θ` is above every best `π` of the range; and one with the latest trials below. | the same | `betaGeo_best_below`, `betaGeo_best_above` | `CountsCeilingBetaBest` |  |
| Theorem 15b (iii) | The bound next to `φ = 0`, by the rows that start late and end, or else in its closed form over `w`. | the same | `betaGeo_near_late`, `betaGeo_near_early` | `CountsCeilingBetaBest` |  |

### counts_windows

What was tried and found: [`notes/counts_windows.md`](notes/counts_windows.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 16 | If every row starts at the first number of its window, or every row ends at the last one, there is no best NegativeBinomial. | any windows | `negBin_window_none` | `CountsWindowNegBin` |  |
| Theorem 17 | Else there is one exactly if some member is at least as likely, in the same windows, as every edge law of (a) to (d), each under its own condition. | any windows | `negBin_window_best_iff` | `CountsWindowNegBinIff` |  |
| Theorem 18 | The log-likelihood is `C - W`, both convex in `(log a, log q)`, and neither falls. | any windows; with every window shut also at `q ≥ 1` | `negBin_window_two_convex`, `negBin_shut_two_convex` | `CountsWindowCeiling` |  |
| Theorem 19 (a) | Over a box it is at most the highest `C - Λ` at the corners, `Λ` any plane nowhere above `W`; on an edge with the corners of the far side. | any windows | `negBin_window_ceiling_plane`, `negBin_window_ceiling_edge_a`, `negBin_window_ceiling_edge_q` | `CountsWindowCeiling` |  |
| Theorem 19 (b) | It is at most `C` at the far corner less `W` at the near one. | any windows | `negBin_window_ceiling_ends` | `CountsWindowCeiling` |  |
| Theorem 19 (c) | It is at most the sum of `n log P(y ≤ b)` at the near corner over the rows that end. | any windows | `negBin_window_ceiling_low` | `CountsWindowCeiling` |  |
| after Theorem 19 | Near `a = 0`, `q = 1`: the ceiling by the chance `w` to pass the first trial, and the closed form of the best `w`. | rows seen from the start in open windows; the other rows by themselves | `negBin_window_corner`, `corner_best_share` | `CountsWindowCover` |  |
| Theorem 20 | If finitely many boxes cover, with ceilings at most `ℓ₀` at the edges and `ℓ₀ + δ` elsewhere, there is a best answer, and none is above `ℓ₀ + δ`. | any windows | `negBin_window_cover` | `CountsWindowCover` |  |
| Theorem 21 | The log-likelihood is strictly concave in the page's numbers; so there is one peak at most, and one point of slope 0. | failures and running units, late entry too; `F₀` a Gamma, LogNormal, InverseGaussian or Rayleigh | `promotion_concave`, `promotion_one_peak`, `promotion_flat_best`, `promotion_four_one_peak` | `PromotionRows`, `PromotionBest` | The climb, which is Lemma 2. |
| Theorem 22 | There is one highest point with `q = 0`; there is a best answer exactly if `s > 0`; else that point is above every member, and they come as near to it as one likes. | watched from new; failures at two ages, for the Rayleigh at one | `promotion_gamma_exists`, `promotion_lognormal_exists`, `promotion_inverse_gaussian_exists`, `promotion_rayleigh_exists` | `PromotionBest` |  |
| Theorem 23 (a) | At each shape there is one highest point, a member exactly if `s(b) > 0`. | watched from new, one failure age is enough; `F₀` a Weibull | `promotion_weibull_shape` | `PromotionWeibull` |  |
| Theorem 23 (b) | The two bounds on `P(b)`, and `P(b) → -∞` at both ends. | the same, failures at two ages | `promotion_weibull_bound_one`, `promotion_weibull_bound_two`, `promotion_weibull_ends` | `PromotionWeibullEnds` |  |
| Theorem 23 (c), (d), (e) | There is a highest point over all shapes; if `s > 0` at the shape of the best Weibull there is a best answer; and when there is none. | the same | `promotion_weibull_highest`, `promotion_weibull_best`, `promotion_weibull_none` | `PromotionWeibullBest` |  |
| Theorem 24 | The ceiling between two shapes, the cover, and the test that `s(b) < 0`. | the same | `promotion_weibull_chord`, `promotion_weibull_cover`, `promotion_weibull_edge_test` | `PromotionCeiling` |  |
| Theorem 25 | With every failure at one age the log-likelihood has no upper limit. | failures and running units, late entry too; the eight families of the page | `promotion_one_age` | `PromotionOneAge` |  |
| Theorem 26 | When there is no best BetaGeometric: (a), (b) and (c). | any windows | `betaGeo_window_none` | `CountsWindowBetaIff` |  |
| Theorem 26a | Units all looked at once: a whole curve of best answers if `φ > v`, none if `φ ≤ v`. | one shut window, the two rows of the page | `betaGeo_looked_once` | `CountsWindowBetaOnce` |  |
| Theorem 27 | There is a best BetaGeometric exactly if some member is at least as likely, in the same windows, as every edge law under which the data are possible. | any windows, some row with `s > e` | `betaGeo_window_best_iff` | `CountsWindowBetaIff` |  |
| Theorem 28 (a) | On each square `log A`, `log g_j`, `log h_j` and `log M(s, t)` are convex and do not fall. |  | `betaGeo_logs_convex` | `CountsBetaParts` |  |
| Theorem 28 (b), (c) | So are `Ψ_j` and `G` where the page's `k_j` and `K` are large enough. |  | `betaGeo_psi_convex`, `betaGeo_G_convex` | `CountsBetaParts` |  |
| Theorem 28 (d) | In which directions `R(s, t)` and `A / h_j` rise, and at which corners they are highest. |  | `betaGeo_pass_rises`, `betaGeo_square_rises`, `betaGeo_box_corners` | `CountsBetaParts` |  |
| after Theorem 28 | `ℓ = C - W` with the weights of the page, whichever sets are written in the first way; both are convex and do not fall. | any windows | `ell_eq`, `betaGeo_two_parts`, `betaGeo_sides_convex` | `CountsBetaSplit`, `CountsBetaCeiling` |  |
| Theorem 29 (a) | Over a box `ℓ` is at most the highest `C - Λ` at the corners; on an edge at those of the far side. | any windows; at `A = B = 0` no unit seen from the start in an open window | `betaGeo_ceiling_plane`, `betaGeo_ceiling_edge_u`, `betaGeo_ceiling_edge_v`, `tangent_below` | `CountsBetaCeiling` |  |
| Theorem 29 (b) | It is at most `C` at the far corner less `W` at the near one, on an edge, on two or on none. | the same | `betaGeo_ceiling_ends` | `CountsBetaCeiling` |  |
| Theorem 29 (c) | Near `A = B = 0`: `E log(1 + δ - w) + L log w` and the other rows. | any windows | `betaGeo_ceiling_corner` | `CountsBetaCover` |  |
| Theorem 29 (d) | The cover. | any windows | `betaGeo_window_cover` | `CountsBetaCover` |  |
| Theorem 30 | At a given baseline the log-likelihood is concave in the coefficients, strictly if the covariates of the rows that say something span the space. | any censoring, no windows | `odds_one_peak` | `CountsOdds` |  |
| Theorem 31 | The page's four units have two local maxima, at the page's points and with its values. | the four units | `odds_two_peaks` | `CountsOddsTwo`, `IntervalJets` |  |

### cox

What was tried and found: [`notes/cox.md`](notes/cox.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| "Exact ties", the chance | The term's integral is the chance that all deaths come before all survivors, for independent exponential lives with the rates `e^η`. | Any event with a survivor | `comesFirst_is_chance` | `CoxExact.lean` |  |
| "With one death all four are the same" | So they are, without weights. | Any | `one_death_same`, `one_death_exact` | `CoxEvents.lean`, `CoxExact.lean` |  |
| Theorem 1 | The log partial likelihood is concave; the term of an event does not change along a direction that is level there, and has a second derivative below 0 everywhere along any other. | Any | `cox_concave`, `cox_level_or_bends` | `CoxRows.lean` |  |
| Lemma D | `Var f ≤ E(f'² / U'')` under the density `e^(-U)`. | Any `U` with `U'' > 0` whose slope is below 0 somewhere and above 0 somewhere, any bounded `f`; the page's are such | `cox_variance` | `CoxVariance.lean` |  |
| Lemma E | A term does not fall along a direction that never falls at its event, goes to `-∞` along any other, and has an upper bound that does not depend on the coefficients. | Any | `cox_rises_or_falls` | `CoxRows.lean` |  |
| "`L` is a linear space and lies in `N`" | So it does. | Any | `cox_level_space` | `CoxRows.lean` |  |
| Theorem 2 | There is a best answer exactly if every direction that never falls is level; the best answers are one of them plus all level directions; there is only one exactly if only 0 is level; if not there is none, and the likelihood rises for ever along each direction that never falls and is not level, from any coefficients. | Any | `cox_best_answers` (`Answers` says the four) | `CoxRows.lean` |  |
| After Theorem 2 | Only 0 is level exactly if the differences of rows in one risk set, of all events together, span the space of the coefficients. | Any | `cox_level_span` | `CoxRows.lean` |  |
| "It is not enough that the covariates have full rank" | For the page's three units the likelihood is the same at every `β`. | Those | `ties_full_rank_is_not_enough` | `CoxTies.lean` |  |
| Theorem 3 (a) | Efron's ties have a best answer, or only one, exactly when Breslow's have, whatever the weights of either. | Any | `ties_efron_breslow` | `CoxTies.lean` |  |
| Theorem 3 (b) | The same of the exact ties and Kalbfleisch and Prentice's. | Any | `ties_exact_kalbfleisch` | `CoxTies.lean` |  |
| Theorem 3 (c) | A best answer, or only one, with the exact ties gives the same with Breslow's. | Any | `ties_exact_gives_breslow` | `CoxTies.lean` |  |
| Theorem 3 (d) | Neither holds the other way round: the page's four units and its two units. | Those | `ties_four_units`, `ties_two_units` | `CoxTies.lean` |  |
| Theorem 3 (e) | With no two failures of a stratum at one age the conditions of all four are the same, and without weights the likelihoods too. | Such | `ties_none` | `CoxTies.lean` |  |
| Theorem 4, its proof | Theorem 2 holds of every sum over events of terms in the page's form, with any shares above 0, of their own at each event. | Any | `fits_shared` | `CoxFits.lean` |  |
| Theorem 4, by cause | There is a best answer for all causes exactly if each cause has one, and Theorem 2 holds for each. | Any | `fits_by_cause` | `CoxFits.lean` |  |
| Theorem 4, `FineGray` | Theorem 2 holds with the units that failed of another cause kept at risk; their weights `G(t-) / G(x-)` are above 0 without any condition where nobody enters late, `G` from the stratum or from all. | Any | `fits_fine_gray`, `fits_fine_gray_weights`, `fits_gone_at_risk` | `CoxFits.lean` | With late entry the weights are supposed above 0 where they are needed, as the code asks |
| Theorem 4, matched sets | Theorem 2 holds for the sets with a case and a control; with `exact` a set without a control has the term 0. | Any | `fits_matched_sets`, `fits_set_without_control` | `CoxFits.lean` |  |
| Theorem 4, case-cohort samples | Theorem 2 holds for `prentice`, `lin-ying`, `barlow` and `borgan-ii`; for `prentice` a case from outside is at risk at its own event alone. | Any such sample | `samples_case_cohort`, `samples_outside_alone` | `CoxSamples.lean` |  |
| Theorem 4, `CoxAalen` | The slope is 0 exactly at a best answer, so there is a root exactly if `N = L`, and one exactly if `L = {0}` as well. | Any groups | `samples_aalen_root`, `samples_aalen` | `CoxSamples.lean` | That the equations are this slope is Theorem 22 of the page on the fits by other measures, which is not used or shown here |
| Theorem 5 | Self-Prentice's form has a best answer exactly if `A(d) < 0` for every `d` that is not in `L`; the best answers are one of them plus all of `L`; it goes to `+∞` where `A(d) > 0`. | Any cases, with a subcohort at risk at each, any weights | `subcohort_answers`, `subcohort_best_iff`, `subcohort_ends`, `subcohort_enough` | `CoxSubcohort.lean` |  |
| After Theorem 5 | The page's eight units: the last row of its table, its sum 0, and that there is no best answer. | Those | `subcohort_eight_row`, `subcohort_eight` | `CoxSubcohort.lean` |  |
| Theorem 6 | `ℓ - P` has a best answer exactly if every free direction that never falls is level, so always where every column is penalised; and at most one if `L ∩ F = {0}` and `α < 1`, or if `L = {0}`. | Any; a penalty by columns or by groups | `penalised_some`, `penalised_every_column`, `penalised_unique` | `CoxPenalty.lean` |  |
| Theorem 6, "there can be more if not" | A covariate given twice: with the lasso alone a whole segment is best, with any ridge the two are equal; and data with two best answers. | Any such; two units | `penalised_twice`, `penalised_twice_ridge`, `penalised_more_than_one` | `CoxPenalty.lean` |  |
| Theorem 7 | If `y = λ ρ < 1` there is one best answer, and the likelihood is nowhere more than `(y + (1 - y) log(1 - y)) / ρ²` above its value where the search stopped. | Any, not with exact ties; the sums of Theorem 4; Self-Prentice's form | `ceiling_rows`, `ceiling_ties`, `ceiling_shared`, `ceiling_subcohort` | `CoxCeiling.lean` |  |
| Theorem 8 | With exact ties the number of Theorem 6 of "Proofs That a Fit Has a Solution" is a ceiling, and there is a best answer. | Any | `exact_fit_in_hand` | `CoxExactFit.lean` | How near the slopes are is Theorem 10 of `semiparametric.rst`: here `ρ` is any bound on their errors |
| "What the code asks" | The code's "strict" is "not level" where the conditions hold; asking the kept columns is asking all; the information at any `β` is level in the same directions; the linear programme's sum for Self-Prentice tells the directions outside `L`; the series for a small `y` is no lower. | Any | `code_strict`, `code_no_survivor`, `code_columns_kept`, `code_information`, `subcohort_code`, `ceiling_small` | `CoxCode.lean`, `CoxSubcohort.lean`, `CoxExactFit.lean` | The rounding of all these |

### degradation_joint

What was tried and found: [`notes/degradation_joint.md`](notes/degradation_joint.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | A continuous function that every way out sends to infinity has a least value, and what is as low as a place is closed and bounded | closed and open sets | `least_on_closed`, `least_on_open`, `least_of_ways_out` | DegradationLimits |  |
| Lemma 2 | A sum of `T` exponentials has at most `T - 1` zeros | any | `exponentials_zeros` | DegradationLimits |  |
| Lemma 3 | `rho` is convex, falls, its slope rises from -1 to -1/2, `rho v + v / 2` falls to `log sqrt(2 pi)` | any shape | `gamma_rho_hasDerivAt`, `gamma_rho_slope_rises`, `gamma_rho_slope_left`, `gamma_rho_slope_right`, `gamma_rho_convex`, `gamma_rho_falls`, `gamma_rho_stirling`, `gamma_rho_ge`, `gamma_rho_left` | DegradationGammaShape |  |
| Lemma 4 | The negative log-likelihood of a gamma process in its parts, each but one at least 0 | any stresses, increments of 0 | `gamma_in_parts`, `gamma_parts_nonneg` | DegradationGamma |  |
| Lemma 5 | The chance of a small gamma increment falls at a known rate | any shape | `gamma_chance_small` | DegradationGammaChance |  |
| Theorem 1 | A gamma process has a best answer if and only if the data are not noise-free and have no standstill | any stresses that span, increments of 0 | `gamma_best_iff`; without a limit `gamma_no_limit_if_noise_free`; `gamma_none_if_standstill`; in plain words `gamma_plain_best_iff` | DegradationGammaBest, DegradationGammaExists, DegradationGammaPlain |  |
| Theorem 2 (a) | One peak at most, and no other point with a slope of 0 | no stress, no increment of 0 | `gamma_plain_one_flat`, `gamma_plain_one_peak` | DegradationGammaPlain |  |
| Theorem 2 (b) | With one covariate there can be two peaks, and two that are equally good | the increments 1, 4, 1 over the times 1, 6000, 1 at the stresses -1, 0, 1 | `gamma_two_peaks` | DegradationGammaPeaks | the numbers of the page's own example, which are a computation; those of Lean are other data, on which two answers are the best |
| Theorem 3 | A climb converges to the best answer from any start | no stress, no increment of 0, rates not all the same | `gamma_climb_arrives`; Theorem P4 on any space `climb_arrives` | DegradationClimb | the climb is in `(log alpha, log beta)` |
| Theorem 4 | A ceiling of what other parameters can gain | no stress, no increment of 0 | `gamma_plain_ceiling`, `gamma_plain_entropy_pos` | DegradationGammaPlain |  |
| Theorem 5 | The floor over a simplex, from its corners | any stresses, no increment of 0 | `gamma_cover_whole`; its parts `gamma_entropy_floor`, `gamma_cover_simplex`; the cost with the best rate `gamma_cover_cost` | DegradationGammaFar, DegradationGammaFloor, DegradationGammaCover |  |
| Theorem 6 | The floor outside a simplex, from its boundary | any stresses, no increment of 0 | `gamma_cover_outside` | DegradationGammaFar |  |
| Theorem 7 | The floor over a triangle and outside a box | increments of 0, no stress | `gamma_zero_part_convex`, `gamma_rest_convex`, `gamma_zeros_triangle`, `gamma_zeros_outside` | DegradationGammaZeros |  |
| Lemma 6 | The best drift and variance at each `g`; none if `S = 0` | any stresses | `wiener_best_at_clock`, `wiener_no_limit_if_exact` | DegradationWiener |  |
| Theorem 8 | When a Wiener process has a best answer | any stresses that span | `wiener_none_if_exact`, `wiener_none_if_unbalanced`, `wiener_best_if_balanced`, `wiener_best_iff` | DegradationWienerExists |  |
| Theorem 9 | One peak without stress; with one covariate at most `M / 2`, and there can be two, and two that are equally good | no stress; one covariate | `wiener_one_peak`, `wiener_peaks_le`, `wiener_two_peaks`, `wiener_two_best` | DegradationWienerPeaks, DegradationWienerTie | the page's number 21.8926, a computation: Lean says that there is such a number between 12 and 60 |
| Theorem 8, the text under it: both happen in (c) | In (c) there can be a best answer and there can be none | the increments 1/10, 1, 0 at the stresses 0, 1, -1, and 1/10, 1, 1, 0 at 0, 1, 2, -3 | `wiener_both_happen` | DegradationWienerBoth |  |
| Theorem 10 | The floor over a simplex and outside one | any stresses | `uPart_convex`, `hPart_convex`, `wiener_cover_simplex`, `wiener_cover_outside` | DegradationCovers |  |
| Theorem 11 (a) | The log-likelihood of a destructive test is concave in `(a, c, b)` | exact, at least, at most; Normal, LogNormal (through the logs), Logistic, Gumbel, GumbelLEV: `breaks_responses` | `breaks_concave` | DegradationBreaks |  |
| Theorem 11 (b) | With an exact row there is a best answer if and only if no direction is free, and only one | the same, two times or more | `breaks_best_iff`, `breaks_best_unique`, `breaks_none_if_free`; in plain words `breaks_exact_off_path` | DegradationBreaksBest, DegradationBreaks |  |
| Theorem 11 (c) | With none, if and only if besides the slope in `b` at the best point with `b = 0` is above 0 | the same | `breaks_censored_best_iff`, `breaks_censored_unique`, `breaks_slope_in_b` | DegradationBreaksBest |  |
| Theorem 11, the text under it | Fewer than three rows never have a single best answer | the same | `breaks_two_rows` | DegradationBreaksBest |  |
| Theorem 11, all at one time | All units broken at one time, or all readings censored at levels on one path: a best answer is never the only one | the same | `breaks_never_single` | DegradationBreaksBest |  |
| Theorem 11, peaks and convergence | One peak at most; a climb with `b > 0` converges, with no exact row from any start above the best with `b = 0` | the same | one best answer: `breaks_best_unique`, `breaks_censored_unique`; `breaks_climb_arrives`, `breaks_censored_climb_arrives`, by Theorem P4 on an open set, `climb_arrives_in` | DegradationBreaksBest, DegradationBreaksClimb, DegradationClimb |  |
| Theorem 11, the fit in hand | Theorems P5 and P6 with `d = 3` | the same | `breaks_ceiling` (Theorem P5) | DegradationBreaksClimb | Theorem P6 is `fit_gap` of FirstPageCeiling, for any concave function and any number of parameters; it needs `breaks_concave` alone |
| Theorem 12 (a) | A path through every exact reading, on the right side of the others, leaves none | Weibull, LogLogistic | `positive_none_if_path` | DegradationPositive |  |
| Theorem 12 (b) | Exact readings on no one path, at two times or more, and none "at most" outside them: there is one | the same | `positive_best_inside` | DegradationPositiveBest |  |
| Theorem 12 (c) | With two times in all there is one peak at most | the same, with an exact reading | `positive_two_one_peak` | DegradationPositiveTwo |  |
| Theorem 26 (a) | A closed path that explains every row leaves none | Weibull, LogLogistic, any exact reading | `positive_none_if_explained`, `positive_no_limit_if_explained` | DegradationPositive |  |
| Theorem 26 (b) | Nor is there one where the path can turn about the exact readings | the same | `positive_none_if_turns` | DegradationPositive |  |
| Theorem 26 (c) | Else, without an open end, there is one | the same | `positive_best_without_end`; what is left at the edges `positive_edges` | DegradationPositiveBest |  |
| Theorem 26 (d) | With open ends each `M_e` is reached, once, and there is one if and only if some path does as well as every `M_e` | the same | `positive_side_best`, `positive_best_iff` | DegradationPositiveSide, DegradationPositiveEnds |  |
| Theorem 26 (e) | The slope `D_e` at the greatest `M_e` that is enough; with three times and both ends open it is above 0 | the same | `positive_weibull_if_rises`, `positive_loglogistic_if_rises`, `positive_loglogistic_at_one`, `positive_three_both_open`; that slope is what it is called: `endSlope_is` | DegradationPositiveEnds |  |
| Theorem 26 (f) | With three times none if `D_e ≤ 0` | the same | `positive_three_none` | DegradationPositiveEnds |  |
| Theorem 26, the text under it: no exact reading | A closed path strictly on the right side of every row leaves none | the same, no exact reading | `positive_none_if_all_censored` | DegradationPositive |  |
| Theorem 26, the text under it: convergence | A climb converges where (b) and (c) of Theorem 12 hold | the same, two times in all, an exact reading, a best answer | `positive_two_climb_arrives` | DegradationBreaksClimb | the climb is in `(a, c, b)` with `a + c φ = -b log α`, which is the page's `(-b log α₁, -b log α₂, b)` but for a linear change |
| Theorem 26, in plain words | The short rule for three times and a Weibull response | the same, a best line for the readings at the other two times | `positive_three_rule`; one half for a LogLogistic response as well: `positive_three_rule_none` | DegradationPositiveRule |  |
| Theorem 13 | There is always a best path that is linear in its parameters; the only one exactly where the columns are independent, for the four paths with as many different times as parameters | linear, logarithmic, Lloyd-Lipow, quadratic | `linear_path_best`, `linear_path_only_iff`, `linear_path_times`, `powers_independent_iff` | DegradationLinearPaths |  |
| Theorem 14 | A best exponential path, at most `m (m - 1) / 2` peaks, and two can be equally good; the same for a power path | readings above 0, any number at a time | `exp_path_best`, `exp_path_peaks`, `exp_path_two_best`, `power_path` | DegradationExpPaths | the numbers of the example (1.0028 at 2.87, and the peak at 0), which are a computation |
| Theorem 15, Michaelis-Menten | A best path where one is below both limits; there can be none; at most `2 m - 3` peaks, `(3 m - 4) / 2` with readings above 0 | times above 0 | `mm_path_best`, `mm_path_none`, `mm_path_peaks`, `mm_path_peaks_pos` | DegradationCurvedPaths, DegradationCurvedPeaks |  |
| Theorem 15, offset exponential | The same with its three limits; none where the middle one of three readings is the highest or the lowest; at most `(m² (m + 1) + 2 m - 2) / 4` peaks | any times | `offset_path_best`, `offset_path_none`, `offset_path_peaks` | DegradationOffset, DegradationOffsetPeaks |  |
| Theorem 16 | The angle between the readings and the path turns at no more than `Λ` | the four paths | `angle_exp_path`, `angle_power_path`, `angle_mm_path`, `angle_offset_path`; the general step `angle_lipschitz`; the least squares `least_squares_angle` | DegradationAngleRates, DegradationAngles |  |
| Under Theorem 16, what the code does | Beyond the cells the angle is next to that of a limit; no path has a sum of squares below `‖y‖² sin² m`, so none is more than `n log(here / sin m)` better; and there is a best path where the limits are farther | the four paths, `y` less its mean for the offset one | the ends `exp_path_end`, `offset_path_end`, `mm_path_end_low`, `mm_path_end_high`; the cover `exp_path_cover`, `power_path_cover`, `mm_path_cover`, `offset_path_cover`; the gap `path_gap`; a best path `exp_path_best_by_ends`, `mm_path_best_by_ends`, `offset_path_best_by_ends` | DegradationPathCover | the arithmetic of the computer (rounding) in the angles at the middles; the ends and the best path of a power path are those of the exponential one in `log x` |
| Theorem 17 | The restricted likelihood has a highest point over `s > 0` and all covariances | any designs with independent columns, `z` that span | `reml_best`; with `R = 0` there is no limit: `reml_no_limit` | DegradationRemlExists, DegradationRemlNone |  |
| Theorem 18 | None where a marker is without noise | any joint model: several markers, links, failure modes, a proportional hazard or a clock, late entry and right truncation, any correlations | `joint_none_without_noise` | DegradationJointNoise |  |
| Theorem 19 (a) | None where the hazard's covariates separate the items | several modes, no late entry nor truncation | `joint_none_separated` | DegradationJointSeparation | it asks that the likelihood is finite at the parameters in hand; where the rows settle (Lemma 7) it always is |
| Theorem 19 (b) | None where one law puts every failure at its own age | several modes, late entry and right truncation | `joint_none_one_law` | DegradationJointOneLaw |  |
| Theorem 19, two stages | (a) and (b) for the lives, each given one path | the same | `joint_two_stage_none_separated`, `joint_two_stage_none_one_law` | DegradationJointSeparation, DegradationJointOneLaw |  |
| Lemma 7 | What a life adds is at most a multiple of 1 and the sizes of the path parameters for a failure at a known age, and at most 1 else | several modes, both ways | `joint_life_le`; a row with a continuous slope is as it asks: `smooth_settles` | DegradationJointDensity |  |
| Theorem 20 | With the lifetime's parameters held in a bounded set the others cannot run off, and there is a best answer | several markers and modes, no late entry nor truncation | `joint_marker_held`, `joint_best_held` | DegradationJointRunOff, DegradationJointHeld |  |
| Theorem 21 | A peak that is seen through a known error is one | any | `peak_seen_through_an_error` | DegradationLimits |  |
| Theorem 22 | None where the last one seen failed, `2 k > n` | one mode, a proportional hazard, a link on the value, late entry and right truncation | `joint_none_last_failed` | DegradationJointLastFailure |  |
| Theorem 23 | None where more items failed at one age than speak against it | one mode, both ways, `β = 1` | `joint_none_ties` | DegradationJointTies |  |
| Theorem 24 | A way to the threshold on which the likelihood stays above a number above 0 | one mode, a proportional hazard | `joint_threshold_never_out`, `thresholdWay_held` | DegradationJointNeverOut |  |
| Theorem 25 | None where all known ages of failure are one | as Theorem 22 | `joint_none_one_age` | DegradationJointOneAge |  |

### direct_lr_bounds

What was tried and found: [`notes/direct_lr_bounds.md`](notes/direct_lr_bounds.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| "The law has a density ..." | The four densities are above 0, continuous, bounded, log-concave and densities, with the second slope of the log below 0 | - | `smallest`, `greatest`, `logistic`, `normal`, `families_bend` | Families |  |
| "The map ... is one-to-one" | Two Weibulls with the same `b` and `a` are the same | - | `weibull_unknowns` | Families | the other families and the regressions |
| The four terms | The terms of the page are those of the package's Weibull, but for `-log x` of a failure at a known age | any row without a window | `weibull_term` | Families | the other families: compared by numbers, below |
| Prékopa's theorem, quoted for Lemma 1 | The chance of the range between two is at least the weighted geometric mean of theirs | - | `Law.between_logconcave`, `Law.log_between_concave`, `Law.log_S_concave`, `Law.log_F_concave` | Law | proven for this use, on the line; not the general theorem |
| Lemma 1 | The log-likelihood is concave where `b > 0` | any rows without windows, counts above 0, covariates | `members_page_concave` (general: `members_lik_concave`) | Members |  |
| Lemma 1a | The same on a flat that held parameters leave; with `b` held no failure is needed | as above | the same two theorems, with the map `A` | Members | which equation a held parameter is (the list above the lemma) |
| Theorem 1 | The members that a bound allows are convex, closed and bounded, with `b` above a number above 0 | as above, with a failure at a known time or between two, or `b` held; a highest point with a negative definite matrix of second slopes | `members_page_closed_bounded` (general: `members_closed_bounded`, `members_core`) | Members |  |
| "So nothing is open" | A continuous function has its least and greatest value among the members, at members | as in Theorem 1 | `members_extremes` | Members |  |
| "Where it is open": `ℓ` goes on to `b = 0` | Without a failure at a known time or between two, the log-likelihood is concave on the whole space | rows still running or found failed | `open_lik_concave` | Open |  |
| "Where it is open", `R_0` empty | The members are convex, closed and bounded, with `b` above a number above 0 | any concave function on the whole space with a top that bends | `open_edge_empty` | Open |  |
| "Where it is open", `R_0` not empty | `b` has no bound above 0; the time of a share has no upper bound where `R_0` has a point with `a + g'z < q`, and no lower one where it has one with `a + g'z > q` | as above | `open_no_least`, `open_time_unbounded` | Open | the time is on the scale of the law: no lower bound there is the start of the support for a law of the log of the time |
| "And only then" | If all of `R_0` has `a + g'z > q` there is an upper bound, and if all has `a + g'z < q` a lower one | as above | `open_time_bounded` | Open | a point with `a + g'z = q` is left open, as on the page |
| Lemma 2 | The planes at some places fence the members in, and give a number for each direction | any concave function | `fence_plane`, `fence_every_direction`, `fence_reach` | Reach |  |
| The rest `ρ` and the distance `ϱ`, below Lemma 2 | What is added where the weights give a direction only nearly, and how far a member can be | as above | `fence_reach_with_rest`, `fence_distance` | Reach |  |
| Theorem 2 | From any place the end is at most so far, and the place drawn in is a member | any concave function | `reach_from_place`, `reach_member`; both in one: `reach_encloses` | Reach |  |
| Theorem 3 | The same for a ratio of two linear quantities | any set | `reach_ratio` | Reach |  |
| Zeros: "Theorem 1 holds as it stands" | Also with a share that failed at once, with covariates of its own | zeros beside any rows without windows | `once_closed_bounded`, `once_figure` | Zeros |  |
| Lemma 3 | `f` rises with each of the two numbers and is convex | - | `both_rises_convex` | Zeros |  |
| Theorem 4 (a) | `f` is nowhere on the figure above its highest corner | any convex function that rises with both | `figure_below_corners` | Zeros |  |
| Theorem 4 (b) | `f` is nowhere below the tangent's number | any convex function with a slope at the place | `figure_above_tangent` | Zeros |  |
| Corollary of Theorem 4 | A quantile is at most, or at least, `v` at every member exactly if `f` says so | lives on the log of the time | `quantile_ends`, and that there is such a time: `failedBy_exists` | Zeros |  |
| Corollary of Theorem 4, first half, at `v = 0` | Every member's time is 0 exactly if `log(1 + e^o)` is at least `-log(1 - p)` at each: what the code's 0.0 rests on | any | `quantile_ends_at_zero` | Zeros |  |

### direct_moments_and_spacings

What was tried and found: [`notes/direct_moments_and_spacings.md`](notes/direct_moments_and_spacings.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The curve `G` has these three slopes, with these signs, bounds and values at 0 and 1. | Any `t > 0` | `weibull_moment_curve` | `DirectMomentsCurve.lean` |  |
| Lemma 2 | The root of `G` is strictly concave, 0 at 0, and starts with the slope `π / √6`. | `t ≥ 0` | `weibull_moment_root_concave` | `DirectMomentsCurve.lean` |  |
| Theorem 1 | There is one root, and five steps from the start leave at most `2.3e-17` of it. | Any `c > 0` | `weibull_moment_steps` | `DirectMomentsWeibull.lean` |  |
| "As a product" (no number) | The gamma functions as a product whose factors are all above 1. | `t ≥ 0` | `weibull_moment_product` | `DirectMomentsSeries.lean` |  |
| Lemma 3 | `G` as a sum by powers, and how much is left after a term. | `0 ≤ t < 1` | `weibull_moment_series` | `DirectMomentsSeries.lean` |  |
| Theorem 2 | The root moves by between a half and the whole of the part by which `c` moves. | Any `c > 0` | `weibull_moment_root_slope`; without a second order term `weibull_moment_root_moves` | `DirectMomentsWeibull.lean` |  |
| Lemma 4 | The curve `P` is these two sums; it rises, bends up, and has these values and this bound on its bend. | `0 ≤ s < π²` | `loglogistic_moment_curve` | `DirectMomentsTangent.lean` |  |
| Theorem 3 | There is one root, and four steps from the start leave at most `1.7e-18` of it. | Any `p` between 0 and 1 | `loglogistic_moment_steps` | `DirectMomentsLogLogistic.lean` |  |
| Theorem 4 | The root moves by between `8 / π²` and the whole of the part by which `p` moves. | The same | `loglogistic_moment_root_slope` | `DirectMomentsLogLogistic.lean` |  |
| "A shape near 2" (no number) | The shape is at least `(8 / π²) (1 - p)` above 2. | The same | `loglogistic_shape_above_two` | `DirectMomentsLogLogistic.lean` | That `1 - p > 1 / n` for `n` ages: it is Theorem 8 in other words, not written out |
| Theorem 5 | The matrix of second slopes is below 0 in every direction; there is one best answer; Newton's halved steps reach it from any start, and in the end square the distance. | Seven families; failures at two different ages, or two or more at one age and a unit found failed before it or running after it; any censored units | `spacings_newton`, `spacings_one_best`; the steps for any such function `halved_newton_arrives`; the rows `rows_hill`; the families' distribution functions `weibull_ff`, `loglogistic_ff`, `lognormal_ff`, `normal_ff`, `logistic_ff`, `gumbel_ff`, `gumbel_lev_ff` | `DirectSpacingsFit.lean`, `DirectSpacingsNewton.lean`, `DirectSpacingsRows.lean` |  |
| Lemma 5 | The second slope of the log of the chance of a range is minus the mean of something above 0. | Any law whose log density bends down; two ends, or one | `range_second_slope`, `left_second_slope`, `right_second_slope` | `DirectSpacingsLaw.lean` |  |
| Theorem 6 | In one window the product of spacings is the likelihood of the made-up rows, each seen only in the window. | Any distribution function; a window with or without each end | `spacings_window`; without the logs `spacings_product_window` | `DirectSpacingsWindow.lean` |  |
| Theorem 7 | For just the pairs named there is one member with the mean `m` and the variance `v`, and it is the one given. | Any `m`, and `v > 0` | `weibull_one_member`, `loglogistic_one_member`, `lognormal_one_member`, `normal_one_member`, `logistic_one_member`, `gumbel_one_member`, `gumbel_lev_one_member` | `DirectMomentsOne.lean`, with the moments in `DirectMomentsLaws.lean` |  |
| Theorem 7, the data of a Beta | Ages between 0 and 1, not all alike, have a variance above 0 and below `m (1 - m)`, `m` their mean: so there is a Beta with their mean and variance. | failures at known ages between 0 and 1, with counts or weights | `beta_variance_room` | `FailuresAlone` |  |
|  |  |  | `gamma_one_member`, `exponential_one_member`, `rayleigh_one_member`, `uniform_one_member`, `beta_one_member` | `DirectMomentsOthers.lean` |  |
|  |  |  | `inverse_gaussian_one_member`, `birnbaum_saunders_one_member`, `birnbaum_saunders_other_form` | `DirectMomentsRoots.lean` |  |
|  |  |  | `poisson_one_member`, `geometric_one_member`, `negative_binomial_one_member`, `beta_geometric_one_member` | `DirectMomentsCounts.lean` |  |
| Theorem 8 | The variance over the squared mean is below the number of units less 1, and what follows for a LogNormal and a Weibull. | Two units or more, ages above 0, counts (or weights) of 1 or more | `sample_moments_bound` | `DirectMomentsWeibull.lean` |  |

### equivalence_ageing

What was tried and found: [`notes/equivalence_ageing.md`](notes/equivalence_ageing.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | A failure's density by a clock, and that a pace of covariates only moves the log age. | One failure | `two_clocks_density` | `EquivalenceModel` |  |
| Theorem 1 | Weibull, LogNormal, LogLogistic: a best answer exactly if no share gives one combined age, not all of these rows read 0 on one clock, and some `k` does as well as the second clock alone. | An exact failure, any censoring, no late entry | `two_clocks_best_iff` | `EquivalenceBest`, with `EquivalenceExists`, `EquivalenceNone` |  |
| Corollary | The third holds of itself where a failure has not been on the second clock. | The same | `two_clocks_third_of_itself` | `EquivalenceBest` |  |
| "Deciding 1" | Two failures that differ have one age at one `k` at most. | Two failures | `two_failures_one_age` | `EquivalenceBest` | Failures all alike: that each other row then leaves one linear inequality in `k`; and the arithmetic |
| Theorem 2 | Exponential: the same without the first condition. | As Theorem 1 | `two_clocks_best_iff_exponential` | `EquivalenceBest` |  |
| Theorem 3 | Gamma: a best answer exactly if the first holds and `D(k) ≤ D(∞)` for some `k`. | Failures alone | `two_clocks_best_iff_gamma` | `EquivalenceGamma`, with `EquivalenceGammaShape` |  |
| Proposition 1, first; Proposition 2 | No upper limit if one age suits every row at some share, an end included. | An exact failure, any censoring, late entry or not | `late_entry_no_limit`; for a Gamma `late_entry_no_limit_gamma` | `EquivalenceEntry`, `EquivalenceGammaNone` |  |
| Proposition 1, second; Proposition 2 | No best answer if one age is inside every range. | No exact failure, some unit known to have failed, late entry or not | `no_failure_no_best`; for a Gamma `no_failure_no_best_gamma` | the same two |  |
| Theorem 4 | Exponential: concave in the two rates; strictly, with one best and no lower peak, if two readings are not in one proportion. | Any censoring, late entry | `two_clocks_exponential` | `EquivalenceExponential` |  |
| Theorem 4a | All in one proportion: best at `k = 0`, none, or every `k` alike. | The same | `two_clocks_one_proportion` | `EquivalenceExponential` |  |
| Theorem 4b | For each of three families two best answers, at `k` and `1 / k`, `k` not 1. | The data named | `two_clocks_two_best` | `EquivalenceTwoBest` | The page's decimals: other bounds are used, with room to spare |
| Theorem 5 | Gamma: the best `k` is the Exponential's, there is one at most, and no lower peak. | Failures alone, at different rates of use | `two_clocks_same_clock_gamma`, `two_clocks_one_peak_gamma` | `EquivalenceGamma` |  |
| Lemma 2 | The log of the effective age bends up, its slope is between 0 and the longest gap, and what it is far out. | Any gaps above 0 | `service_age_bends_up` | `EquivalenceGaps` |  |
| Lemma 3 | The highest density is `-N log Δ` within a constant. | Failures | `service_density_highest`; for a Gamma `service_density_highest_gamma` | `EquivalenceSpread` | Stronger than the page for a Gamma: at every `Δ`, not only up to 1 |
| Theorem 6 | Exponential life: a best answer exactly if some failure is below the greatest and some above the least time since a service; it is the only one. | Failures and units running, late entry or not | `service_exponential` | `EquivalenceService` |  |
| Theorem 7 | Enough for a best answer. | An exact failure, any censoring, no late entry | `service_enough` | `EquivalenceEnough` |  |
| Theorem 8 | Where the highest log-likelihood goes as `b → ∞` and `b → -∞`. | Failures alone; Weibull, LogNormal, LogLogistic, Gamma | `service_far_right_apart` (1), `service_far_right_often` (2), `service_far_right_one` (2 and 3), `service_far_left`; for which families: `highest_bySpread`, `highestGamma_bySpread` | `EquivalenceEnds` | For a Gamma the first line is bounded from below too |
| Theorem 9, 1 | Power rate, `p` held: a best answer exactly if no `θ` gives one age and some does as well as the limit at 0. | An exact failure, any censoring, no late entry | `power_rate_best_iff` | `EquivalenceBest` |  |
| Theorem 9, 2 | Both free: no upper limit if a failure is at the longest time since a service. | The same | `power_rate_no_limit` | `EquivalencePower` |  |
| Theorem 10 | A climb goes to the best answer. | Those of Theorems 4 and 6 | `two_clocks_climb_arrives`, `service_climb_arrives`; for any strictly concave function `climb_concave` | `EquivalenceClimb` |  |
| Theorem 11 | One ceiling at every `q`. | Any censoring, covariates | `equivalence_one_ceiling`; the pair of lines `equivalence_pair_of_lines`; a Gamma, failures alone `equivalence_one_ceiling_gamma` | `EquivalenceCeiling`, `EquivalenceGammaShape` |  |
| Theorem 12 | The ceiling over a range is at most the larger of two numbers. | The same | `equivalence_range`, `equivalence_range_exponential`, `equivalence_range_pair`; for a Gamma `equivalence_range_of_convex` with `gamma_ceiling_bends_up` | `EquivalenceRange`, `EquivalenceHalfLines` |  |
| "The bends used" | Which way each log age bends. |  | `equivalence_age_bends_down`, `equivalence_age_bends_up`, `service_age_bends_up`, `power_age_bends_up` | `EquivalenceRange`, `EquivalenceGaps` |  |
| "The cover": the ends | A clock with readings of 0; `b → ∞`; `b → -∞`; `p → ∞` with `θ` held: what settles a whole half-line. |  | `two_clocks_half_line`; `service_age_far`, `service_half_line_right`, `service_half_line_right_exponential`, `service_half_line_right_gamma`, `service_half_line_right_pair`; `service_age_far_left`, `service_half_line_left`; `power_half_line` | `EquivalenceHalfLines` | How the code chooses its ranges |
| Theorem 13 | A cover that is settled: nothing is more than `1e-6` above the fit, and there is a best answer. | Any censoring, covariates, an exact failure | `equivalence_cover_all`, `equivalence_cover_best` | `EquivalenceCover` |  |
|  |  | The same without an exact failure: ranges settled by the pair of lines | `equivalence_cover_all_unseen`, `equivalence_cover_best_unseen` | `EquivalenceCover` |  |
|  |  | An Exponential, any censoring; a Gamma, failures alone | `equivalence_cover_all_exponential`, `equivalence_cover_best_exponential`, `equivalence_cover_all_gamma`, `equivalence_cover_best_gamma` | `EquivalenceCoverOthers` |  |
| "An Exponential on two clocks" | Tangent planes: a ceiling, and a best answer. | Any censoring, late entry, no covariates | `two_clocks_planes` | `EquivalencePlanes` | That the code's places and slopes are as the theorem asks (by hand: at `k = 0` it takes places on both sides in `u`, so some plane falls in `u`; every slope in `v` is at most 0, and not all are 0, as along `v = 0` that slope falls strictly with `u` where a failure or the linear part has any of clock 2; so along every way out some plane falls), and rounding: Theorems 5 and 6 of "Proofs That a Fit Has a Solution" (`fit_verified`), which also serve the Exponential life with an exponential rate, concave everywhere (`ell_strict`) |
| "There is none" | Everything is below the edge's value: no best answer. |  | `equivalence_none_at_edge`, `equivalence_edge_unseen` | `EquivalenceHalfLines` | The three shapes for the edge of a Weibull with late entry |
| Theorem 14 | Late entry, Weibull: a ceiling over a rectangle. | Failures and units running; two clocks, or a power rate with `p` held | `late_entry_best_scale`, `late_entry_rectangle`; with a known term that moves `late_entry_rectangle_known`, `late_entry_known_line` | `EquivalenceLateEntry` |  |
| After Theorem 14 | Large and small shapes, at each `t` (so `C` may be any number); and that pieces which cover the model prove it of all. | The same | `late_entry_large_shapes`, `late_entry_small_shapes`; `late_entry_cover` | `EquivalenceHalfLines`, `EquivalenceLateEntry` | Ages that go to 0 at an end; which strips the code takes |

### first_page

What was tried and found: [`notes/first_page.md`](notes/first_page.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The log of the chance of an interval is strictly concave in its two ends, one of which may be infinite. | Any `Law` | `interval_log_concave`, `below_log_concave`, `above_log_concave` | `FirstPageLaw.lean` |  |
| Lemma 2 | The density is at most `A e^(-B abs(w))`, and an interval all of it `D` or more from 0 has a chance of at most `(2 A / B) e^(-B D)`. | Any `Law` | `law_tails` | `FirstPageLaw.lean` |  |
| Theorem 1 | The log-likelihood is concave in `(a, b)`; strictly, with one peak at most and no other flat point, if there is a failure at a known age or the finite ends of the ranges are not all one time. | Any rows | `first_concave`, `first_strict_concave`, `first_only_peak`; for a family `family_only_peak` | `FirstPageRows.lean`, `FirstPageFamilies.lean` |  |
| Theorem 2 | There is a best answer exactly if no one age explains every row, and only one. | Any rows, with a failure at a known age or a range with two finite ends | `first_best_iff`, `first_one_best_iff`, `first_level_compact`; for a family `family_best_iff`, `family_best_exists_iff`; by name `weibull_page_best_iff`, `lognormal_page_best_iff`, `loglogistic_page_best_iff`, `normal_page_best_iff`, `logistic_page_best_iff`, `gumbel_page_best_iff`, `gumbellev_page_best_iff`, `discreteweibull_page_best_iff` | `FirstPageExists.lean`, `FirstPageFamilies.lean`, `FirstPageMembers.lean` |  |
| Theorem 3 | There is a single best answer exactly if no one age explains every row and the units found failed have the later mean time. | Units found failed and units still running only | `looked_best_iff`, `looked_level_compact`; for a family `family_looked_iff`; by name `weibull_page_looked_iff`, `lognormal_page_looked_iff`, `loglogistic_page_looked_iff`, `normal_page_looked_iff`, `logistic_page_looked_iff`, `gumbel_page_looked_iff`, `gumbellev_page_looked_iff`, `discreteweibull_page_looked_iff` | `FirstPageLooked.lean`, `FirstPageFamilies.lean`, `FirstPageMembers.lean` |  |
| Theorem 4 | A climb with halved steps converges to the best answer: from any start where Theorem 2 gives one, and from any start better than every flat law where Theorem 3 does. The halving stops at each step. | As in Theorems 2 and 3 | `climb_to_best`, `climb_to_best_looked`, `climb_halving_stops`, `climb_converges`, in any parameters that are one-to-one with `(a, b)` and smooth both ways; for a family in its own parameters `family_climb`, `family_climb_looked` | `FirstPageClimb.lean`, `FirstPageFamilies.lean` | That a start better than every flat law exists is inside the proof of `looked_best_iff` and has no theorem of its own. |
| Theorem 5 | If the slopes at some points have 0 between them, the log-likelihood is nowhere above that mix of its tangent planes; and the form with slopes only. | Any concave function, any number of parameters and points | `ceiling_of_slopes`, `ceiling_of_slopes_only` | `FirstPageCeiling.lean` |  |
| Theorem 6 | With slopes computed to within `ρ`, the log-likelihood is nowhere further above the fit than `max_j (abs(G0 - Gj) + 2 ρ) abs(pj)` (`model.maximum_gap`). | Any concave function, any number of parameters; for the families of the page `family_gap` | `fit_gap`, `fit_gap_units`, `slopes_in_units`; `family_gap` | `FirstPageCeiling.lean`, `FirstPageFamilies.lean` | That each slope is computed to within `ρ` is the premise, as on the page: it is about rounding. |
| Corollary of Theorem 6 | Further than `B / r` from the fit the log-likelihood is lower than at the fit; so there is a highest point in that ball if the ball is in the parameter space, which the corners of a simplex show. | The same | `fit_ball`, `fit_ball_highest`, `simplex_holds_ball`, `fit_verified` | `FirstPageCeiling.lean` |  |
| Beside the page: failures alone | The mean of the ages and the root of their mean square distance from it are the one best Normal; those of the log ages are the one best LogNormal. At one age alone the log-likelihood of a Normal has no upper limit. | Failures at known ages, with counts or weights; two different ages for the first | `normal_failures_best`, `lognormal_failures_best`, `failures_one_age_no_limit` | `FailuresAlone.lean` |  |

### frailty

What was tried and found: [`notes/frailty.md`](notes/frailty.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The likelihood | The Weibull and Exponential, one cause or several, and Cox with Breslow's ties are of the general form | all failures and running units | `weibull_atom`, `weibull_failure`, `weibull_level`, `exponential_atom`, `exponential_level`, `breslow_level`, `breslow_separates_iff` | `FrailtyModels` |  |
| Lemma 1 | What a group adds falls off at both ends, evenly over a bounded range of the variance | any group | `tails_of_moments`; `gamma_tails`, `lognormal_tails`, `invGauss_tails`, `stable_tails` | `FrailtyTails`, `FrailtyGamma`, `FrailtyLognormal`, `FrailtyInvGaussBest`, `FrailtyStable` |  |
| Theorem 1 | Where a direction separates one step along it is better, from any parameters, at every law | failures and running units | `frailty_none_if_separated` | `FrailtyNone` |  |
| Theorem 2 | Where none does there is a best answer over each compact set of variances (each range, each one variance) | failures and running units | `frailty_exists_best`, `good_bounded`; `gamma_best_bounded`, `lognormal_best_bounded`, `invGauss_best_bounded`, `stable_best_bounded` | `FrailtyExists` and the files of the laws |  |
| Lemma 2 | Without a gathering direction `A` is bounded above | failures and running units | `gathered_bounded` (`limit_system` for Farkas' lemma) | `FrailtyEnd` |  |
| Theorem 3 | Without either kind of direction there is a best answer over all variances | failures and running units | `gamma_best`, `lognormal_best`, `stable_best` | `FrailtyEnd`, `FrailtyStable` |  |
| Theorem 4 | With a gathering direction, a rising shape for every cause with a failure, and more failures than groups with one, the likelihood has no upper limit | failures and running units, with a level | `frailty_unbounded` | `FrailtyUnbounded` |  |
| Theorem 5 | The inverse Gaussian needs no more than that no direction separates | failures and running units, with a level | `invGauss_best` | `FrailtyInvGaussAll` |  |
| Theorem 6 | With one group every fit with a frailty is lower than one without | failures and running units, with a level; the four laws | `frailty_one_group` | `FrailtyOneGroup` |  |
| Theorem 7 | At one variance the log-likelihood is strictly concave: one best answer, no other peak, no other place with a slope of 0 | failures and running units | `gamma_strict`, `lognormal_strict`, `invGauss_strict`, `frailty_one_best` | `FrailtyConcave` |  |
| After Theorem 7 | The positive stable: concave in `log H` for one failure; for two exactly at `α ≤ 1 / 2`, with the second derivative of the page | one group | `stable_one_concave`, `stable_two_bend`, `stable_two_concave_iff` | `FrailtyStableBend` | More than two failures, which rests on a theorem of Simon (2011) |
| Prékopa's theorem | The inequality of Prékopa and Leindler on the line, which Theorems 7 and 15 use |  | `prekopa_leindler` | `FrailtyPrekopa` |  |
| Theorem 15 | With units inspected the log-likelihood at one variance is concave | failures, running, found between two ages, found failed | `gamma_inspected`, `lognormal_inspected`, `invGauss_inspected` | `FrailtyInspected` |  |
| Theorem 8 | Where no direction separates a climb at one variance converges to the best parameters from any start | failures and running units | `gamma_climb`, `lognormal_climb`, `invGauss_climb`; the climb is `FirstPageClimb.IsClimb` | `FrailtyClimb` |  |
| Theorem 9 | The best at `1 / ν` is a concave `C(ν)` plus a convex `P(ν)`, with the functions of the table | failures and running units, with a level | `gamma_split`, `gammaC_concave`, `gammaP_convex`; the other two laws by `frailty_split` | `FrailtyLevels`, `FrailtyCeiling` |  |
| The second pair | The inverse Gaussian in `μ = ν²`: `G √μ`, concave, and a convex rest from `μ = 0` on, and the Corollary for it | failures and running units, with a level | `half_split`, `halfP_convex`, `half_ceiling` | `FrailtyHalf` |  |
| Tangent planes | A concave function lies below any planes that touch it, whose slopes have 0 inside their simplex | any function | `FirstPageCeiling.ceiling_of_slopes`, for any number of points | `FirstPageCeiling` |  |
| Theorem 9a | The same for any baseline and any likelihood of a group given its frailty | any, units inspected among them | `frailty_split`, `gamma_mixes`, `lognormal_mixes`, `invGauss_mixes`, `concaveOn_gamma`, `gamma_any_baseline` | `FrailtyCeiling`, `FrailtyLevels`, `FrailtyAnyBaseline` |  |
| Corollary | Bounds at two variances and one tangent bound every variance between | as Theorems 9 and 9a | `frailty_corollary`, `frailty_ceiling`, `gamma_ceiling`, `cox_ceiling` | `FrailtyCeiling`, `FrailtyLevels`, `FrailtyCoxFit` |  |
| Lemma 3 | A bound on a concave function from one point near its top | any function | `near_line`, `near_falloff`, `frailty_near` | `FrailtyNear` |  |
| The number `R` | `R = 2 max(max abs(v · y), abs(v_b) / b)` will do for the gamma's braces | failures and running units | `gamma_falloff` | `FrailtyNear` |  |
| `R` for the Cox fit | The same for the brackets of Theorem 11, and the length of a row by blocks without the inverse | as Theorem 11 | `cox_falloff`, `row_length`, `row_by_blocks` | `FrailtyCoxNear` |  |
| Theorem 10 (a) | The end where the variance has no bound | failures and running units | `gamma_end`, `gamma_end_sharp`, `lognormal_end` | `FrailtyEnds` |  |
| Theorem 10 (b) | The end next to a variance of 0 | any that is concave in the parameters | `frailty_near_zero` | `FrailtyEnds` |  |
| The numbers `F` and `q` | (b) with the bounds of the page for each law, and the gamma's second majorant | failures and running units | `gamma_near_zero`, `invGauss_near_zero`, `lognormal_near_zero`, `lognormal_slope`, `gamma_majorant` | `FrailtyNearZero`, `FrailtyNearZeroLognormal` |  |
| Breslow's ties | With the best jumps the likelihood is the criterion of Theorem 11, plus a constant | Cox, Breslow | `breslow_le`, `breslow_ge` | `FrailtyModels` |  |
| Theorem 11 | The Cox criterion: concave in `(β, ω)`; `P` convex, falling, at most 0; `C` concave, rising to 0; the two forms agree; when there is a best answer | Cox, Breslow or Efron, strata and late entry in the risk sets | `coxP_concave`, `coxSup_facts`, `coxC_facts`, `cox_forms_agree`, `cox_best`, `cox_none_if_separated` | `FrailtyCox`, `FrailtyCoxFit` |  |
| Theorem 12 | A bound on `P` next to a variance of 0, and that it is convex | as Theorem 11 | `cox_near_zero`, `cox_near_zero_convex` | `FrailtyCoxFit` |  |
| After Theorem 12 | What the bound leaves is at most `∑ r² / ν`; its slope at a variance of 0; where that is below 0 no small variance is better; `P(0)` without the units of the groups that have no failure | as Theorem 11 | `near_zero_left`, `slope_near_zero`, `none_is_better`, `PL_without` | `FrailtyCoxNear` |  |
| Theorem 13 | The Laplace criterion of one random intercept: at each `s` one best point; and a highest value at a finite `s`, if some failure has units of two groups at risk | Cox, Breslow or Efron, strata and late entry in the risk sets | `laplace_best`, `best_exists_unique`; `PL_along` and `slope_along` for the matrix, minus the second derivative | `FrailtyLaplace`, `FrailtyLaplaceBest` |  |
| Theorem 13a | Where a combination of the covariates separates there is no fit, with any penalty and random effects of any kind | Cox, Breslow or Efron, strata and late entry in the risk sets | `cox_none_if_separated`, `cox_none_any_effects` | `FrailtyCox`, `FrailtyAnyBaseline` |  |
| Theorem 14 | For every `K` there are `2 K` groups with `K` peaks over the variance, each a peak over all parameters | groups of failures, Exponential; gamma, lognormal, inverse Gaussian | `any_number_of_peaks`; `group_limit` for the limit | `FrailtyPeaks`, `FrailtyPeaksLimit` | The computed table before it |
| Theorem 16 (a) | With units inspected, where a direction separates one step along it is better | failures, running, inspected | `inspected_none_if_separated` | `FrailtyInspectedBest` |  |
| Theorem 16 (b) | Where none does, and for a Weibull the data say something of the shape, there is a best answer over each compact set of variances | the same | `inspected_exists_best`, `gamma_inspected_best`, `lognormal_inspected_best`, `invGauss_inspected_best` | `FrailtyInspectedBest` |  |
| Theorem 17 | Without a gathering direction, and with a held group, there is one over all variances | the same | `gamma_inspected_all`, `lognormal_inspected_all` | `FrailtyInspectedEnd` |  |
| Theorem 17a | With a failure in every held group only a direction with a rising shape counts | the same | `gamma_inspected_failures`, `lognormal_inspected_failures` | `FrailtyInspectedEnd` |  |
| The end as a number | From a variance on the log-likelihood is at most the log of the largest density for each held group, plus the highest of the shapes and the logs of the `J_g`; that is concave in the parameters, and the same along moves that shift each held group | the same; gamma, lognormal | `gamma_end_number`, `lognormal_end_number`, `logLik_le_heldSum`, `heldSum_concave`, `heldSum_moves` | `FrailtyInspectedCover` |  |
| Theorem 18 | The inverse Gaussian needs no more than a unit in each group that is not one found failed | the same, with a level | `invGauss_inspected_all` | `FrailtyInspectedInvGauss` |  |
| Theorem 19 | Next to a variance of 0 a group's part is Taylor's polynomial of the third order, within the fourth moment times a bound of the fourth derivative | any smooth likelihood given the frailty, those of units inspected among them | `gamma_taylor`, `invGauss_taylor`, `lognormal_taylor`; the moments `gamma_around`, `invGauss_around`, `normal_around` | `FrailtyTaylor`, `FrailtyCentral` |  |
| The numbers `M` | For all frailties at once: 24 times the coefficient of `t^4` in the product of the units' series, in the frailty and in its log | the same | `fourth_everywhere`, `product_sized`, `unit_sized_u`, `unit_sized_w` | `FrailtyTaylorAll` |  |
| Theorem 19a | The same with the fourth derivative near 1 only | failures, running, inspected | `gamma_taylor_near`, `lognormal_taylor_near`; `gamma_eighth`, `gamma_strays`, `normal_eighth`, `normal_strays` | `FrailtyTaylor`, `FrailtyCentral` |  |
| The numbers `M_r` | The bound of the fourth derivative from those of the log, their values by the cumulants of a unit's `τ`, and the bounds of these | the same | `fourth_near`, `group_logs`, `logs_exp`, `cumulant_bounds`, `cum_bounds` | `FrailtyTaylorNumbers`, `FrailtyCumulants` |  |
| The slope at 0 | The second derivative at a frailty of 1, by the mean and the variance of each `τ` | the same | `slope_at_none` | `FrailtyTaylorNumbers` |  |
| How it is used | With tangent planes about the best without a frailty, no variance up to `θ₁` is better; the numbers at `θ₁` serve for all below | the same | `inspected_near_none`, `gamma_share`, `lognormal_share`, `gammaRest_rises`, `lognormalRest_rises`, `code_radius` | `FrailtyTaylorUsed` |  |
| The bounds on `B` | Each hazard is highest and lowest over the simplex at a corner, the likelihood lowest at one; the mean and the variance of `τ` rise with its ends; so the second and the third derivative lie between the numbers of the code | the same | `hazard_corner`, `lik_corner`, `mean_rises`, `var_rises`, `second_within`, `third_within` | `FrailtyTaylorCorners` |  |
| Why the regions cover everything | Ceilings next to a variance of 0, over finitely many pieces, and at the end, all at most `T`: then nothing is above `T` at any variance | any log-likelihood with the split of Theorem 9; units inspected | `regions_cover`, `inspected_cover` | `FrailtyInspectedCover` |  |
| The trapezoid rule | Its error over the whole line, for a function analytic in a strip (Trefethen and Weideman) |  | `trapezoid_error` | `FrailtyTrapezoid` |  |
| Lemma 4 | With the step of the page the rule is off by less than `3 exp (-45)`, and `10^-18` for `D + 1` and `D + 2` | failures and running units, lognormal | `lognormal_rule_exact` | `FrailtyRuleExact` |  |
| After Lemma 4 | Where the sum is cut off, and what that loses | the same | `ends_exact` (`right_end`, `left_end`) | `FrailtyRuleEnds` |  |
| Lemma 5 | The same with units inspected, and what is lost where the sum is cut off | failures, running, inspected; gamma, lognormal | `gamma_rule`, `lognormal_rule`, `ends_inspected` (`tilt_le` for Brascamp and Lieb, `cut_off`) | `FrailtyRuleInspected`, `FrailtyRule`, `FrailtyTilt` |  |
| After Lemma 5 | The integrals of the slopes in `φ`: Lemma 5 with one more in `m`, and `x₀` for the lognormal; and where `f` has fallen by `50 + x₀` or `50 + T` each of them has fallen by 50 | the same | `lik_slope`, `gamma_slope_rule`, `lognormal_slope_rule`, `top_moves`, `slope_ends` | `FrailtyRuleSlopes` |  |
| Lemma 6 | A group watched from its entries is one of the kind above with another hazard and variance | gamma, inverse Gaussian | `gamma_shifts`, `invGauss_shifts` | `FrailtyLate` |  |
| Theorem 20 | Where no direction escapes there is a best answer over each range of the variance | late entry by groups, one cause | `gamma_late_bounded`, `invGauss_late_bounded` | `FrailtyLateBest` |  |
| After Theorem 20 | For an Exponential without covariates one group watched from the start is enough; a direction that escapes with a rising shape gathers | the same | `exponential_escapes`, `escapes_rising` | `FrailtyLateEdge` |  |
| Theorem 21 | With no gathering direction too, over all variances | the same, gamma, with a failure | `gamma_late_best` | `FrailtyLateBest` |  |
| Theorem 22 | Where every group entered late the log-likelihood has a finite limit as the level goes up, and may rise to it | the same | `gamma_every_late` | `FrailtyLateEdge` | The example, which is computed |
| Theorem 23 (a) | Along a way that meets the conditions the log-likelihood tends to a number, and along any other to `-∞` | several causes, gamma, late entry by groups | `ways_limit` | `FrailtyWays` |  |
| Theorem 23 (b) | The ways are a cone of linear inequalities, made by finitely many rays; the condition on the late entries goes over to them | the same | `cone_forms`, `ways_rays`, `late_of_sum` (`minkowski_weyl` for Minkowski and Weyl) | `FrailtyRays`, `FrailtyCone` |  |
| Theorem 23 (c) | The limit along a way is not above that along one of its rays | the same | `ways_sup`, `grows_on_ray` | `FrailtyRays` |  |
| Theorem 24 | The incidence where the hazards at some covariates grow | several Weibull or Exponential causes, any law | `incidence_limit` | `FrailtyIncidence` |  |

### gamma_beta_gompertz_one_peak

What was tried and found: [`notes/gamma_beta_gompertz_one_peak.md`](notes/gamma_beta_gompertz_one_peak.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 8 | If for every shape and direction there are `α`, `λ` with (i) and (ii), a point without a slope is the best answer, and a strict peak | failures at known ages, one at least, units still running at ages above 0, any weights | `gamma_one_peak_of_tilts`, `gamma_strict_peak_of_tilts` | `GammaBetaGompertzTilts.lean`, `GammaBetaGompertzOnePath.lean` |  |
| Theorem 19, part 1 | There are such numbers for shapes up to 2 | none | `tilted_small` | `GammaRunningSmall.lean` |  |
| Theorem 19, part 2 | And for shapes from 2 on | none | `tilted_large` | `GammaRunningTilts.lean` |  |
| Theorem 19 | One point without a slope at most, and it is the best answer | as Lemma 8 | `gamma_one_peak` (`tilted`) | `GammaRunningTilts.lean` |  |

### gamma_direct

What was tried and found: [`notes/gamma_direct.md`](notes/gamma_direct.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The unknowns, and *A unit that nearly all of its kind outlast* | The means over all ages: `E[σ] = E[ρ] = E[σρ] = 0`, `E[σ²] = A`, `E[ρ²] = 1/q²`, `ρ = √k e / q` | one law | `whole_means` | `GammaDirectSums.lean` |  |
| The unknowns | `log k - ψ(k) = ∫ η(t) e^{-kt} dt`, `1/2 < β < 1`, `A` falls from 1 to 1/2, and `e^{-P} / N` is the density of `log x` | none | `log_sub_psi`, `beta_bounds`, `gamma_spread_falls`, `gamma_spread_at_zero`, `gamma_spread_at_infinity`, `gammaDens_scaled`, `gammaSurv_scaled`, `integral_core` | `GammaDirectDigamma.lean`, `GammaDirectScale.lean` |  |
| Lemma 1 | The first three slopes of a failure's part and of a running unit's, along any line, and `-1/√12 ≤ k A'(k) ≤ 0` | one unit | `slope_one`, `slope_two`, `slope_three`, `spread_slope_bounds`, `running_slopes` | `GammaDirectSlopes.lean`, `GammaDirectDigamma.lean`, `GammaDirectRunning.lean` |  |
| Before Theorem 1 | `s ≥ 0`, 0 only where all are at one age, and then no Gamma is the best | failures at known ages, any weights | `gamma_failed_one_age` | `GammaDirectFailed.lean` |  |
| Theorem 1 | One best Gamma: the mean `x̄` and the one shape with `log k - ψ(k) = s` | failures at known ages, two different ones, any weights | `gamma_failed_one_best` | `GammaDirectFailed.lean` |  |
| Theorem 1 | Newton's steps fall, never pass the root, and are off by at most 0.29, 0.025, 1.8e-4, 9e-9, 3e-17 | the same | `gamma_failed_steps` | `GammaDirectFailed.lean` |  |
| Theorem 1 | How far below the highest the log-likelihood is at any `u ≥ u*` | the same | `gamma_failed_ceiling` | `GammaDirectFailed.lean` |  |
| Theorem 2 (i) | There is a best Gamma exactly where failures are at two ages or some unit runs on beyond theirs | failures, one at least, and units still running, any weights | `gamma_running_best_iff` | `GammaDirectBest.lean` |  |
| Theorem 2 (i) | Then `L → -∞` on every way out, and one point alone has no slope: the best answer, a strict peak | the same | `gamma_running_one_best` | `GammaDirectBest.lean` |  |
| Theorem 2 (ii) | The steps of the page go to the best answer from any start | the same | `gamma_climb_arrives` | `GammaDirectBest.lean` |  |
| Theorem 2 (ii) | Where the `w_i` are above 1e-9, in the end `t = 1`, `M = H`, and the distance is squared | the same | `gamma_climb_squares` | `GammaDirectBest.lean` |  |
| Lemma 2 | In a move of the length `1 / (500 q)` at most the third slope of one unit is at most `1030 q³ R` | one unit | `third_failed`, `third_running_one`, `third_running_two` | `GammaDirectUnit.lean` |  |
| Theorem 3 | One look: a best answer within `ρ`, higher by `γ² / μ` at most | as Theorem 2 | `gamma_one_look`, `least_eigenvalue` | `GammaDirectLook.lean` |  |
| Corollary 1 | One `R` for all the units still running up to an age | as Theorem 2 | `rTwo_rises`, `rOne_rises`, `rOne_le_rZero`, `gamma_one_look_fewer` | `GammaDirectLook.lean` |  |
| Lemma 3 (i) | A sum over Gauss's twelve places on a piece is off by at most `ε(ϱ)` times the integral of `Π^p e^{-P}`, that for `h` by `ε(ϱ)` of itself | one piece of the net, or a shorter one inside it | `piece_products`, `piece_heavy` (`gauss_error`) | `GammaDirectPieces.lean`, `GammaDirectGauss.lean` | the twelve places and weights are taken as a rule that is exact up to the degree 23 (`Rule`); that the numbers in the program are such a rule is not shown |
| Lemma 3 (ii) | What is beyond the ends of the net is nothing beside the rest | a net with `P ≥ 60.5` at its left end, and 60.5 more than at the last unit at its right end | `sums_beyond`, `sums_before` | `GammaDirectNet.lean` |  |
| Lemma 3 (ii) | So the slope of a running unit is off by `75 q (ε' R + 1e-20)` at most and its second slopes by `900 q² (ε' R + 1e-20)` | one unit | `beyond_off`, `before_off` | `GammaDirectSums.lean`, `GammaDirectOff.lean` |  |
| Corollary 2 | Theorem 3 with that allowed for | as Theorem 2 | `gamma_one_look_sums`, `slopeLen_le`, `half_by_sums` | `GammaDirectLookSums.lean` |  |
| Corollary 2 | `R` by its sums, and the number of Corollary 1 for a group of units by its sums, are not too small by more than a share 0.001 and `1e-15` a unit | one unit, or a group; the means of `Π` at most 700 | `rowR_off`, `rZero_off`, `rLast_off` | `GammaDirectLookSums.lean` |  |

### larger_families

What was tried and found: [`notes/larger_families.md`](notes/larger_families.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Fact 1 | The integral over one variable of a function that is log-concave in all of them is log-concave in the others. | none | `families_prekopa`, `families_prekopa_line` | `LargerFamiliesPrekopa` | That it is strict where the density is; more than one variable of integration (the page needs one). |
| Fact 3 | A log-concave density with the highest value `M` is, further than `D > 2 / M` from its place, at most `M e^{-D M / 2}`, and the chance beyond at most `2 e^{-D M / 2}`. | none | `families_fall_right`, `families_fall_left` | `LargerFamiliesDensity` | Densities that are 0 somewhere (no member of the page's families is). |
| Lemma 1 | At fixed shapes the log-likelihood is concave in the spread and the place, and strictly where the rows have two different finite ends or a failure at a known age. | every kind of row, any weights | `families_place_concave`, `gg_place_concave`, `ew_place_concave`, `gf_place_concave` | `LargerFamiliesPlace`, `LargerFamiliesFLaws` | Nothing. |
| Lemma 2 | A concave function in the plane is nowhere above the best of its values at three points about its top by more than `r² (1 + η)`. | none | `families_three_points`; on a part of the plane, as `ρ > 0` is: `families_three_points_on`, `families_three_points_of` | `LargerFamiliesCeilings`, `LargerFamiliesCells` |  |
| Lemma 3 | Between two shapes no member is above `C` plus the lower of two lines, each from a bound on all members at one shape and one member at another; and that is highest at an end or where the lines cross. | every kind of row, any weights | `families_between_shapes`, `families_highest_of_lines`; with members `families_cell`, `families_cell_at_zero`, `gg_rest_concave`, `ew_rest_concave`; for the best at each shape, with both lines or one, and down to 0: `top_concave`, `families_cell_below`, `families_cell_after`, `families_cell_before`, `families_cell_below_zero` | `LargerFamiliesCeilings`, `LargerFamiliesShapes`, `LargerFamiliesCells` |  |
| Fact 2 | If densities tend to a density and the laws of members with them, moved and stretched, converge to a law that is no single point, that law has the limit density, moved and stretched. | none | `families_types` | `LargerFamiliesTypes` | Said of log-concave densities that converge, not of any laws (the page uses no more). |
| Limit laws of the GeneralizedGamma | They are power laws that stop at an age and Pareto laws that begin at one, and members come near their log-likelihood. | every kind of row | `gg_limit_laws`, `powerLaw_near`, `logLik_tendsto` | `LargerFamiliesGammaLimits` | That each of these laws is a limit law (members do converge to it: `powerLaw_near`), written as one theorem. |
| Limit laws of the ExpoWeibull | They are power laws that stop at an age and Frechet laws, and members come near their log-likelihood. | every kind of row | `ew_limit_laws`, `ew_power_near`, `ew_frechet_near` | `LargerFamiliesExpoLimits` | The same. |
| Theorem 1 | If no age explains every row and some row is a failure at a known age or an interval, there is a best answer exactly when some member is at least as likely as the best limit law. | every kind of row, any weights | `gg_best_iff`, `ew_best_iff`, `gf_best_iff`; for any family `families_best_iff`, `families_best_iff_limits` | `LargerFamiliesGammaLimits`, `LargerFamiliesExpoLimits`, `LargerFamiliesFBest`, `LargerFamiliesLimits` | Nothing: the limit laws are written out in the theorem (those of the GeneralizedF in `Beats`). |
| Theorem 2 | If one age explains every row there is no best answer, but where every finite end is that age and there are units found failed and units still running: then the laws with the right share of failures by that age are the best, one at every spread. | every kind of row, any weights | `families_no_best_of_one_age`, `families_best_of_one_age`, `families_curve_of_one_age`, `families_no_best_of_one_kind` | `LargerFamiliesOneAge` | Nothing. Shown of any set of laws that is closed under moving and stretching the log age; that the GeneralizedGamma (every `Q`), the ExpoWeibull and the GeneralizedF are such sets is `gg_laws` and `ew_laws` (`LargerFamiliesLaws`) and `gf_laws` (`LargerFamiliesFLaws`). |
| Theorem 3 | With units found failed and units still running only, and no age that explains them all: if the mean age of those found failed is not above that of those running there is no best answer, every law being below `V` and some as near to it as one likes; and in any case there is one exactly when some member is at least as likely as `V` and as every limit law. | units found failed and still running, any weights | `families_no_best_one_sided`, `families_below_level`, `families_near_level`; `families_best_iff_one_sided`, `gg_best_iff_one_sided`, `ew_best_iff_one_sided`, `gf_best_iff_one_sided` | `LargerFamiliesOneSided`, `LargerFamiliesMeans`, `LargerFamiliesFBest` | Nothing. |
| Theorem 4 | The log-likelihood of the GeneralizedGamma is `N c(k)` plus a jointly concave function of the shape, the spread and the place, and `c` is convex. | every kind of row, any weights | `ggamma_jointly_concave`, `ggamma_constant_convex` | `LargerFamiliesGamma` | The formula `c'' = 1 / k - ψ'(k + 1)`. |
| Lemma 5 | The log of the highest density of the GeneralizedGamma's `w` has a second derivative in `Q` of at most `-1/6 + Q⁴ / 12`. | none | `ggamma_top_bend` (with `log_gamma_rest`, Stirling's formula with its rest) | `LargerFamiliesStirling` | The value at `Q = 0` itself (the formula divides by `Q`). It is shown for all other `Q` up to 1 in size, where the page has 1/4. |
| Lemma 6 | The highest value over `w` of the GeneralizedGamma's log density less `m w` is `c_w(Q) + m² g(m Q)`, and with `m` held its part in `g` bends by `m⁴ g''(m Q)`, `g'' ≤ max(1, (1 - m Q)^{-2}) / 6`. | none | `ggamma_tilted_highest`, `ggamma_tilted_bend` | `LargerFamiliesTilt` | The series of `g` (its integral is what is used), and that of `c_w''` in the sum. |
| Lemma 4 | The log of the chance of a range whose ends move with the shape bends, at the best ends, no more than the mean over the range of `h_QQ - h_Qt² / h_tt`. | none | `families_range_bend` | `LargerFamiliesMiddle` | Said as Theorem 5 uses it: of the highest value over the ends with the slopes held, not of the second derivative along each line. Finite ranges; open ends are limits (`held_lim`). |
| Theorem 5 | Next to the Normal: every member with a shape in a cell is, for one of three points at its middle, at most that point's log-likelihood, a line in the shape through its value at one more shape, `K` times a square, and `r² (1 + η)`. | every kind of row, any weights | `ggamma_near_normal`; one row: `range_row`, `failure_row`; a cell as the program has it, its edges and `Q = 0` with it: `below_normal_cell` | `LargerFamiliesNearNormal`, `LargerFamiliesHeldRow`, `LargerFamiliesNormalShape`, `LargerFamiliesGammaCeiling` | The page's `s_i(Q)` and `D_j(Q)` are not named: what the theorem and the formula after it say together is shown. |
| Lemma 7 | With the slopes of a row held, the mean of `λ⁴ max(1, (1 - λ Q)^{-2})` over its range is at most the numbers of the page, at every shape up to `Q ≤ 1/4`. | none | `ggamma_held_fourth`; the parts: `ggamma_fourth_right`, `ggamma_fourth_left`, `ggamma_fourth_about`, `ggamma_fourth_after`, `ggamma_fourth_before` | `LargerFamiliesHeld`, `LargerFamiliesMoments`, `LargerFamiliesMomentsRest` | Nothing. The hazard at 0 is bounded by 0.851 and the density there by 0.39895, the program's numbers; both are shown. |
| Theorem 6 | If the numbers of the cells next to the Normal and of those of Lemma 3 down to `k = 0`, on both sides, are at most `B`, no GeneralizedGamma has a log-likelihood above `B`; and a member that is no lower than both limit laws (and than `V` for one-sided rows) shows that there is a best answer. | every kind of row, any weights, no one age that explains them all | `ggamma_ceiling`, `ggamma_exists` | `LargerFamiliesGammaCeiling` | That the numbers are right: they are the program's (its best points, their values and slopes, and the rounding). |
| Theorem 7 | If the best power law that stops at the last failure has `λ_T < 1`, every GeneralizedGamma with `Q > 0` and `k = 1 / Q²` below the page's `k₀` is less likely than it; and if every other member is too, there is no best answer. | every kind of row, any weights; failures at the last age, and every other range that has a beginning begins before it | `ggamma_small_below`, `ggamma_none`, and for `Q < 0` with the Pareto law `ggamma_small_below_pareto`, `ggamma_none_pareto`; shared with Theorem 12: `families_small_shapes`, `families_small_enough` | `LargerFamiliesNoneOf`, `LargerFamiliesNone`, `LargerFamiliesNoneMirror` | Nothing. The page's step for a rate known to a part in 10⁷ is `families_rate_between` (`LargerFamiliesNoneRate`), with the program's own checks for conditions. |
| Theorem 12 | The same for the ExpoWeibull and `μ`, with 0, `2 / √e` and 2 in the place of `γ`, `1 / e` and 1. | the same | `expow_small_below`, `expow_none` | `LargerFamiliesNoneOf`, `LargerFamiliesNone` | Nothing: the same step for the rate. |
| The limit laws of the GeneralizedF | Each is a GeneralizedGamma, a power law that stops at an age, a Pareto law that begins at one, or a law with two exponential tails; and members come as near to the log-likelihood of each as one likes. | every kind of row, any weights | `gf_limit_laws`, `gf_near_gg`, `edge_near` | `LargerFamiliesFLimitLaws`, `LargerFamiliesFLimits`, `LargerFamiliesFBest` | Nothing. Shown from the density about its peak, on one of three scales (`hb_steady`, `hb_normal`, `hb_power`, `hb_twoTails`), not from the two Gamma variables. |
| Theorem 13 | With `p = s₁ / (s₁ + s₂)` held the log-likelihood of the GeneralizedF is `N C(s)` plus a jointly concave function of `(s, ρ, a)`, `C` convex; as `s` falls to 0 it tends to that of a law with two exponential tails; and of the best `T(p)` of these, `T - N log p` never rises and `T - N log (1 - p)` never falls. | every kind of row, any weights | `genF_jointly_concave`, `genF_logLik_tendsto`, `twoTails_le`, `twoTails_best_moves`; the package's parameters: `genF_eq_placed`, `placed_eq_genF` | `LargerFamiliesF` | Nothing. (The last claim speaks of `T` where it is a number.) |
| Theorem 14 | The likelihood of the Beta4 has no upper limit exactly when some failure is at a known age and either no row's range ends before the first such age, or none begins after the last. | every kind of row, any weights, on the age itself | `beta4_no_limit_iff` | `LargerFamiliesBeta4` | Said of the members under which the data are possible (Lean's log of 0 is 0). |
| The ExpoWeibull's density | It is strictly log-concave: `V ≥ (1 + min(μ, 1)) v / 2 > 0`. | none | `expoweibull_bend_ge` | `LargerFamiliesExpoWeibull` |  |
| Theorem 8 | The log-likelihood of the ExpoWeibull is `N (μ log μ - μ)` plus a jointly concave function of the shape, the spread and the place. | every kind of row, any weights | `expow_jointly_concave` | `LargerFamiliesExpoShape` |  |
| Theorem 9 | For `μ ≥ 1` the best log-likelihood of the ExpoWeibull over the spread and the place bends by at most `N (1.5 + 0.25 log μ) / μ²`. | every kind of row, any weights, no one age that explains them all | `expow_profile_bends`, with `expoweibull_second_core` | `LargerFamiliesExpoProfile`; the inequality in `LargerFamiliesExpoSecond` and `LargerFamiliesExpoCells`, the paths in `LargerFamiliesExpoPaths` and `LargerFamiliesExpoStep`, `LargerFamiliesLocal` | Nothing. Shown for every `μ ≥ 1`, not only `log μ ≤ 160`, and without the page's computation. Said as "`Λ` plus `N (1.75 log μ + log² μ / 8)` is concave", which is what Lemma 3 uses. |
| Theorem 10 | No ExpoWeibull with `μ ≥ e^L`, `L ≥ 15`, has a log-likelihood above the larger of two numbers, one of them the highest value of a concave function of the spread and the place that does not depend on `μ`. | every kind of row, any weights, no one age that explains them all | `expow_beyond`, `expow_bars_concave` | `LargerFamiliesExpoBeyond`, `LargerFamiliesExpoBars`, `LargerFamiliesExpoLarge` | Nothing. An interval has the integral of `ḡ` cut off below `-L log L`: the same where it begins above that, as on the page, and no more elsewhere. |
| Theorem 11 | If the numbers of the cells up to `e^L` and the two past it are at most `B`, no ExpoWeibull has a log-likelihood above `B`; and a member that is no lower than both limit laws (and than `V` for one-sided rows) shows that there is a best answer. | every kind of row, any weights, no one age that explains them all | `expow_ceiling`, `expow_exists` | `LargerFamiliesExpoCeiling` | That the numbers are right: they are the program's (its best points, their values and slopes, and the rounding). |

### limited_share

What was tried and found: [`notes/limited_share.md`](notes/limited_share.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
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
| Theorem 6 | No member is more than `Δ + (n_F - W) abs φ₁ + abs(s (φ₁ - φ₀))` above the numbers of a search. | exact failures and running units | `limited_share_gap` | `LimitedShareGap` | `Δ` is a hypothesis, as on the page; the rounding |
| Theorem 7 | The bound on a triangle of `(a, b)`. | all rows of the page | `limited_share_triangle` | `LimitedShareGap` | – |
| Theorem 8 | Gamma, Beta: as Theorem 1. | all rows of the page, and for the Beta ranges that end at 1 | `limited_share_gamma_best`, `limited_share_beta_best`; on the way `gamma_all_ways_out`, `beta_ways_out`, `limited_share_gamma_iff`, `limited_share_gamma_exists`, `limited_share_beta_iff`, `limited_share_beta_exists` | `LimitedShareSolved`, `GammaBetaGompertzBetaWays`, `LimitedShareGather`, `LimitedShareGammaBeta` |  |
| Theorem 9 | No member is as high as the best of all masses with three ends or more; with two and with one, exactly when the page says so. | rows without an exact failure | `limited_share_three`, `limited_share_two`, `limited_share_one` | `LimitedShareLevel` | – |
| "How the code knows that no choice is above `S`" | None is, if no slope is above the weight of all rows, and only then. | rows without an exact failure | `limited_share_no_law`, `limited_share_moved` | `LimitedShareAnyLaw` | The rounding |

### logistic_peaks

What was tried and found: [`notes/logistic_peaks.md`](notes/logistic_peaks.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Equation (range) | The log of the chance of a stretch, with any ends, is the two `s` and `L`. | any stretch | `log_inStretch` | `LogisticPeaksRows` | – |
| Equation (whole) | The log-likelihood of the rows is the one written out. | all rows | `ageLik_eq` | `LogisticPeaksRows` | – |
| "So `V ≥ 0`, `C ≥ V` and `K ≥ 0`" | So it is for legal rows. | all rows | `wholeOf_fair` | `LogisticPeaksRows` | – |
| The place `y_*` | Ages measured from any place, with `a - b y_*` for `a`, give the same log-likelihood. | all rows | `ageLik_from` | `LogisticPeaksRows` | – |
| "for a LogLogistic `b = β`, `a = β log α`" | Its log-likelihood is that of the Logistic of the logs of the ages less a constant, and the peaks are the same. | all rows but a unit still running at the age 0, which adds 0 | `logisticPeaks_loglogistic`, `logisticPeaks_loglogistic_peak` | `LogisticPeaksLog` | – |
| Lemma 1 | A sum of `g / (m + e)^k` has no more zeros, each as often as it is one, than `g` has changes of sign. | any numbers | `logisticPeaks_zeros` | `LogisticPeaksZeros` | – |
| Equation (slope) | It is the slope in `a`. | all rows | `slope_eq`, `hasDeriv_ageLik` | `LogisticPeaksOneShape` | – |
| Theorem 1 (a) | At every `b` at most `S` zeros of the slope, or it is 0 everywhere, and at most `(S + 1) / 2` best `a`. | all rows | `logisticPeaks_slope_zeros`, `logisticPeaks_best_count`, `logisticPeaks_best_of_localMax` | `LogisticPeaksOneShape` | – |
| Theorem 1 (b) | With `S = 1`, first above 0, one best `a` with a strict rise and fall, or strictly monotone; so all peaks are on one curve. | all rows | `logisticPeaks_ridge`, `logisticPeaks_one_curve` | `LogisticPeaksOneShape` | – |
| Theorem 1 (c) | With `S = 0`, or `S = 1` first below 0, no peak. | all rows | `logisticPeaks_no_peak` | `LogisticPeaksOneShape` | – |
| Theorem 2 | For every `K` there are failures with late entry with `S = 2 K - 1` and `K` best `a` at `b = 1`. | the rows of the page, `n_i = 1, 2, 4, …` | `logisticPeaks_reached` | `LogisticPeaksReached` | – |
| Theorem 3 (a) | At a peak the slope in `a` is 0. | all rows | `logisticPeaks_peak_slope` | `LogisticPeaksOneShape` | – |
| Theorem 3 (b) | Where the slope is 0 and the second one below 0 the zeros are one analytic curve with the slope `-ℓ_ab / ℓ_aa`, and the peaks are those along it. | all rows | `logisticPeaks_curve` | `LogisticPeaksCurves` | – |
| "Where nothing is looked for" | Failures and units running seen from one age, and failures and units found failed seen to one age: a member at which the slope is 0, and so a peak, is above every other member. | these rows, a failure among them, ages inside the window | `logisticPeaks_mirror`, `logisticPeaks_seen_from_flat`, `logisticPeaks_seen_to_flat`, `logisticPeaks_seen_from`, `logisticPeaks_seen_to` | `LogisticPeaksMirror` | Without windows: `LogisticSolved` |
| Theorem 4 (a) | On a box the log-likelihood is at most the highest corner of tangent plane plus `g`. | written out | `logisticPeaks_corner` | `LogisticPeaksCeiling` | – |
| Theorem 4 (b) | On a box it is at most the parabola with `J`. | written out | `logisticPeaks_taylor` | `LogisticPeaksTaylor` | – |
| "`S(1 - S)` falls with the size of `t`" | So it is. | any `t` | `bell_anti` | `LogisticPeaksTaylor` | – |
| "The highest value of a parabola on a rectangle" | It is on an edge, or inside where the slopes are 0 and `J` bends down every way. | any numbers | `logisticPeaks_parabola` | `LogisticPeaksParabola` | – |
| Theorem 5 | The bound for a small `b`. | written out | `logisticPeaks_small` | `LogisticPeaksEdges` | – |
| Theorem 6 | The bound for a large `b`. | written out | `logisticPeaks_large` | `LogisticPeaksEdges` | – |
| Theorem 7 | The bounds beside the boxes. | written out | `logisticPeaks_below`, `logisticPeaks_above` | `LogisticPeaksWhole` | – |
| Theorem 8 | With all bounds below the fit on parts that cover all members there is a best answer, and no member is `ε` or more above the fit. | all rows | `logisticPeaks_ceiling` | `LogisticPeaksWhole` | – |
| "Ages that cancel" | Theorem 8 with `y_1`, `y_J` and `τ` from the ages with `c_j ≠ 0` alone, as in a fit. | all rows | `logisticPeaks_ceiling_kept` | `LogisticPeaksKept` | – |
| "The ages are divided by their stretch" | The log-likelihood changes by a number that is the same for all members. | all rows | `logisticPeaks_unit` | `LogisticPeaksKept` | – |

### logistic_solved

What was tried and found: [`notes/logistic_solved.md`](notes/logistic_solved.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The unknowns, `LogisticPO` | The likelihood is that of the Logistic with the spread `sigma` and the middles `mu + sigma g'z`, and the best answers are the same. | all four kinds | `logisticPO_lik_eq`, `logisticPO_best_iff` | `LogisticSolvedOdds.lean` |  |
| The unknowns, `PO(LogLogistic)` | The likelihood is that of `LogisticPO` at `log alpha`, `1 / beta` and `g` on the logs of the ages, less what does not hang on the parameters, and the best answers are the same. | all four kinds | `loglogisticPO_lik_eq`, `loglogisticPO_best_iff` | `LogisticSolvedOdds.lean` |  |
| The unknowns, `AFT(LogLogistic)` | The likelihood is that of the regression of `LogisticAges.lean` at `log alpha` and `-g`, and the best answers are the same. | all four kinds | `loglogisticAFT_lik_eq`, `loglogisticAFT_best_iff` | `LogisticSolvedOdds.lean` |  |
| Theorem 1 | There is one best answer at most. | all four kinds, and the rows determine the unknowns | `logisticPO_one_best`, `loglogisticPO_one_best` | `LogisticSolvedOdds.lean` | Convexity is not said again: it is of the numbers of the line, `lineLogLik_concave` and `lineLogLik_strictConcave` |
| Theorem 2 (a) | There is a best answer exactly if no direction with `b` not falling agrees with every row. | a failure at a known age or between two | `logisticPO_exists_iff`, `loglogisticPO_exists_iff` | `LogisticSolvedOdds.lean` |  |
| Theorem 2 (b) | There is one exactly if no direction at all agrees and the highest place of all has `b > 0`. | units running or failed by an age only | `logisticPO_exists_iff_looked`, `loglogisticPO_exists_iff_looked` | `LogisticSolvedOdds.lean` |  |
| Theorem 3 | Newton's steps go to the best answer from any start with `b > 0`. | all four kinds | `logisticPO_newton`, `loglogisticPO_newton` | `LogisticSolvedOdds.lean` | The last sentence: that whole steps are taken from some step on, and how fast the distances then fall |
| Theorem 4 | One look says that there is one best answer, how far below its the likelihood is, and how far off it is. | all four kinds | `logisticPO_verified`, `loglogisticPO_verified` | `LogisticSolvedOdds.lean` |  |

### multistate

What was tried and found: [`notes/multistate.md`](notes/multistate.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 (a) | the mean time within a window is below `1 / κ`, and `κ V ≤ m` | a window `w > 0`, `κ > 0` | `multistate_window_mean` | MultistateWindows |  |
| Lemma 1 (b) | the variance of the time within a window is at most `w² / 12` | a window `w > 0`, any `κ` | `multistate_window_variance` | MultistateWindows |  |
| Lemma 2 | the shares seen are the one best, and the difference is `∑ D (r - log (1 + r))` | counts above 0; for the product form also of 0 | `multistate_shares_best`, `multistate_shares_difference`, `multistate_shares_product` | MultistateWindows, MultistateTwoWay |  |
| Theorem 1 | there are best hazards exactly if some unit is known to have stayed for some time, and then they are the one point of zero slope | all four kinds of row, with weights | `causes_constant_best_iff`, `causes_one_zero_slope` | MultistateCauses | after it: the climb; that a late entry is counted from the entry; that the Rayleigh is the Exponential in the squares of the ages |
| Theorem 2 | a fit is short of the best by at most the difference of the shares and that of one concave function | as Theorem 1 | `causes_ceiling` | MultistateCauses |  |
| Theorem 3 | the log-likelihood is concave in the parameters | every way out known, hazards log-linear in the parameters | `causes_covariates_concave` | MultistateCovariates | the remark that it is false with a way out not known |
| Theorem 4 | there is a best answer exactly if every safe direction changes no hazard of a row that says something | as Theorem 3, no unit that left at the time of its entry | `causes_covariates_best_iff` | MultistateCovariates | the climb; that the code's linear programme finds the direction |
| Theorem 5 | there are best rates exactly if in every state that was left some unit stayed, or left at a known time; a rate whose move was never seen is 0 in them, but for the rates out of states in which no gap starts, which are free | visits and moves at known times, every move into a final state | `visits_final_best_iff`, `visits_final_unseen_zero`, `visits_final_free` | MultistateFinal |  |
| Theorem 6 | the shares seen are a ceiling, reached only where every chance is the share seen | groups of gaps, each with a length and rates of its own | `visits_shares_ceiling` | MultistateVisits |  |
| Theorem 7 | without a way back there are best rates if every state that is left, and that a unit can have been in, was seen at a visit that is not its unit's first | visits | `visits_no_return_best_exists` | MultistateNoReturn |  |
| after Theorem 7: a visit that says only "one of several states" | there are best rates if every state that is left, and that a unit can have been in, was seen alone at some visit that is not its unit's first | whole records of visits, each of one state or a set (or with a chance of the record in each state) | `records_sets_best_exists` | MultistateRecords, MultistateRecordsBest |  |
| after Theorem 7: known times, rates that change at given times | there are best rates if every such state was seen, alone, at both ends of a gap that reaches into the period, for every period | whole records: visits, moves at known times from a known state or from any, sets of states, periods | `records_known_times_best_exists` | MultistateRecordsBest |  |
| Theorem 8 | there are no best rates if a state is left for final states only, no visit but a unit's first saw it, and a unit went over some gap that ends in the last period by way of it alone | whole records, as above; also with covariates (rates above 0, of which those out of the state in the period can all be made `c` times as fast) | `records_none_first_visits`, `records_none_first_visits_covariates`; what faster rates do to one gap: `chance_faster`, `exists_faster` | MultistateThrough, MultistateFirstVisits |  |
| after Theorem 8: healthy, ill and dead without recovery | best rates if healthy units were found healthy and ill units ill later; none if nobody was found ill later but one seen ill was found dead; if nobody was ever found ill, deaths straight from health are as good as any | visits, no known times | `illness_seen_best_exists`, `illness_first_visits_none`, `illness_never_seen` | MultistateIllnessCases |  |
| Theorem 9 (a) | with the total rate held the likelihood is log-concave in the share, so that two tops with one total are joined | gaps of any lengths | `two_way_share_concave`, `two_way_tops_joined` | MultistateTwoWay |  |
| Theorem 9 (b) | there are best rates exactly if the two shares that moved add to less than 1, and they are then the only top | gaps of one length, some from each state | `two_way_one_length` | MultistateTwoWayOne |  |
| Theorem 10 (a) | there are best rates exactly if some rates have `ℓ ≥ B` | gaps of any lengths | `two_way_best_iff` | MultistateTwoWay |  |
| Theorem 10 (b) | there are if `c > 0` for the shortest gap; for one length that is the condition of Theorem 9 | gaps of any lengths | `two_way_best_of_shortest`, `two_way_odds_one_length` | MultistateTwoWay |  |
| Theorem 10 (c) | there are none if every gap ends in the same state and some unit moved | gaps of any lengths | `two_way_none_same_end` | MultistateTwoWay |  |
| Theorem 11, first | for every `J` there are gaps of `J + 1` lengths with best rates and `J + 1` peaks | `10000 ^ j` as lengths | `two_way_many_peaks` | MultistateTwoWayPeaks |  |
| Theorem 11, second | there are gaps of two lengths with two best answers | as on the page | `two_way_two_best` | MultistateTwoWayTwoBest |  |
| Theorem 12 | the three ceilings over a range of the total rate | gaps of any lengths | `two_way_ceiling_range`, `two_way_ceiling_above`, `two_way_ceiling_below` | MultistateTwoWayCeiling | rounding, and the search for the highest point in the share |
| Theorem 13 | there are no best rates under the page's three conditions | gaps of any lengths | `two_way_none` | MultistateTwoWayCeiling | rounding |
| Theorem 14 | there is a best answer, and where the times are spread more than the page's bound no best answer has two equal rates, so that there are two | deaths at known times | `illness_best_exists`, `illness_two_best` | MultistateIllnessTwo |  |
| Theorem 15 | the ceiling over a box around a middle at which no chance is 0 | all seven kinds of row, with weights | `illness_box_near`, `illness_box_sizes` | MultistateIllnessBox | rounding |
| Theorem 16 | the ceilings of each chance over any box, with ends of 0 and infinity | as Theorem 15 | `illness_box_one`, `illness_box_second`, `illness_box_last`, `illness_box_rate`, `illness_box_density`, `illness_box_density_split`, `illness_box_density_far` | MultistateIllness | rounding |
| Theorem 17 (a) | the log-likelihood is a sum over the shares and a function of the total rates | every move seen, at a known time or in an interval, with weights | `intervals_split` | MultistateIntervals |  |
| Theorem 17 (b) | there are best rates if every `D_r > 0` and `T_r > 0` | as (a) | `intervals_best_exists` | MultistateIntervalsBest |  |
| Theorem 17 (c) | one top if every interval ends in a final state (and `D_r > 0`, `T_r > 0`); if not, two units have two best answers | as (a); the units of the page, `ε = 0.01` and the times 1 and 7 | `intervals_one_peak`, `intervals_two_best` | MultistateIntervalsPeaks |  |
| Theorem 17 (d) | the ceilings over a box around a middle, and over any box | as (a) | `intervals_box_near`, `intervals_box_any` | MultistateIntervalsBest, MultistateIntervals | rounding |
| Theorem 18 | the likelihood is log-concave, there are best rates, and a flat place is the best one | moves at known times, units seen only because they reached a state in time by one way alone; time spent in every state that is left | `reached_concave`, `reached_best_exists`, `reached_only_best` | MultistateReached |  |
| Theorem 19 | there is a best answer if the rows alone of every cause are enough | causes with a location and a slope, on the age or its log, some with a given slope (Exponential, Rayleigh, any Weibull shape); failures at known ages, windows with an end, causes not known, weights; late entries if all slopes are given | `causes_best_of_alone`; the bound by the causes alone: `lik_le_alone`; continuity: `lik_lawsAt_continuous` | MultistateLawsContinuous, MultistateLawsEnough, MultistateLawsEnoughRates | windows without an end (the package refuses them, and the page's proof asks for an end too) |
| Theorem 20, part 1 | no best answer: the failures from `k` at known ages are at one age, which every row alone allows; the likelihood has no upper limit | any families of laws with a density above 0 on their supports, `k` of a location and a slope; failures at known ages, windows with ends anywhere, causes not known, late entries, weights | `causes_none_one_age`; any family that gathers with a density without limit: `gathering_none_one_age` | MultistateLaws, MultistateLawsNone, MultistateLawsFamilies, MultistateLawsOther | the Beta, the Beta4 and the Uniform (see below) |
| Theorem 20, part 2 | no best answer: all windows of `k` open at one age, just after which its law can gather | as part 1, two or more causes | `causes_none_after_look`, `gathering_none_after_look` | MultistateLawsGather, MultistateLawsFamilies, MultistateLawsOther | as part 1 |
| Theorem 20, part 3 | no best answer: the failures from `k` were found at a first look, with a mean `y` not above that of the others | as part 1, no late entry | `causes_none_flat` | MultistateLawsFlat |  |
| Theorem 20, last sentence | no best answer: an Exponential or a Rayleigh (or a Weibull of any given shape) whose rate can grow without end | windows that open at each unit's entry, two or more causes; one failure at least known to be from `k`, or in a window that ends | `causes_none_at_once` (`laws_none_at_once`) | MultistateLawsFlat |  |
| Theorem 21 | with the ratios of the slopes held, or all slopes given, the log-likelihood is concave in the parameters that are left, so that there is one peak | any number of causes on one axis, with a location and a slope; failures at known ages, windows, units still running, weights; places linear in covariates; no late entry | `ratio_held_concave`, `ratio_held_one_peak`; Prékopa's theorem for a window: `window_concave` | MultistateRatio, MultistateRatioBounds |  |
| Theorem 22 | over a range of ratios the log-likelihood lies below a concave function, also with multipliers | as Theorem 21, with free slopes; for each window and each other cause the bound from its start, from its end, or 1 | `ratio_range_places`, `ratio_range_concave`, `ratio_range_above`, `ratio_range_multiplier` | MultistateRatioBounds |  |
| Theorem 23 | over a box about the fit minus the second derivative of the log of a window's integral is, along any `v`, at least the number of the page | windows with an end, of any number of causes on one axis, places linear in covariates; laws whose log density has a second derivative (`Tame`: proved of the Weibull and the Gumbel, the LogNormal and the Normal, the LogLogistic and the Logistic) | `near_fit_window`; the inequality for any integral: `near_fit_inequality`; the second derivative itself: `window_bend` | MultistateNearFit, MultistateNearFitConcave | that the four integrals of the number are finite is asked for |
| after Theorem 23: the changes | how much a concave function of `z` and its slope change; that minus the second derivative is over an interval least at an end, for each of the laws | as Theorem 23 | `concave_change`, `slope_change`, `normal_survival_rises` (Sampford's inequality), `logistic_survival_ends` | MultistateNearFitVerified |  |
| after Theorem 23: what is proven of the fit | if the bounds of all rows add to something not below 0 along every `v`, the log-likelihood is concave in the box; if it is below the fit outside of the box, there is a best answer, in the box, and the fit is below it by no more than the ceiling there | as Theorem 23; no late entry | `near_fit_concave`, with `near_fit_exact` and `near_fit_running` for the rows that are not windows; `near_fit_verified` | MultistateNearFitVerified | what rests on a computation (the page says what) |
| Theorem 24 | with the names of two hidden states exchanged the likelihood is the same, so that every top has a twin | looks at any times, with moves at known times, any records | `hidden_states_renamed`, `hidden_states_every_peak_twice`, for a strict peak `hidden_states_every_strict_peak_twice` | MultistateVisits |  |
| Theorem 25, part 1 | no best answer: laws that are stretched about an age inside every window | all laws of a location and a slope on one axis | `causes_none_stretched` | MultistateLawsStretch |  |
| Theorem 25, part 2 | with one look at one age: no best answer if no unit is still running; if some are, the best answers are the laws with the shares seen, and there are some with any shapes | laws that can be moved by a factor or by a shift | `looked_once_none`, `looked_once_best`, `looked_once_many`; that any chances can be reached: `moves_reach` | MultistateLawsMove, MultistateLawsShares | laws whose support starts at an age that the move changes (an offset), and laws with a density of 0 in the middle of their support |
| Theorem 25, part 3 | no best answer: one window for all, and a law that gives a chance to the ages before it | the others as in part 2, or of a location and a slope | `one_window_none` | MultistateLawsEarly | as part 2 |
| Theorem 26 | no best answer: all failures of `k` are in the last window | two causes, families as in Theorem 20 | `causes_none_last_window`, `gathering_none_last_window` | MultistateLawsGather, MultistateLawsFamilies, MultistateLawsOther |  |
| after Theorem 26: near a limit | with every unit found failed, in windows that end and do not meet, the likelihood is below the product of the shares seen, under every laws | any laws with a density, causes not known, weights, no late entry | `causes_near_limit` | MultistateLawsLimit |  |

### nonparametric

What was tried and found: [`notes/nonparametric.md`](notes/nonparametric.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | There are points as the page chooses them, and for every distribution there are masses on them that give no row a lower chance. | Rows that say "in this set", sets that can be measured in any space; no truncation | `exists_points`, `masses_enough` | `MassesOnSets.lean` |  |
| Theorem 1 | There is always a best answer, with masses on those points. | The same, no set empty | `exists_setBest` | `MassesOnSets.lean` |  |
| Theorem 2 | The log-likelihood is concave; from anything less likely than another distribution every step towards that one gains; each row's chance is the same at every best answer; and whatever gives the rows those chances is a best answer. | The same | `log_setLik_concave`, `no_lower_peak`, `same_chances`, `best_of_same_chances` | `MassesOnSets.lean` |  |
| Theorem 3 | From any fit that gives every row a chance, every distribution is at most `exp(max G - N)` times as likely; the largest `G` is at one of the points, never below `N`, and is `N` exactly at a best answer. | The same | `ceiling`, `log_ceiling`, `gain_le_of_points`, `exists_gain_ge`, `best_iff_gain` | `MassesOnSets.lean` |  |
| Theorem 4 | The EM never falls, and after `t` steps it is within `N / (t + 1) * sum p* log(p* / p0)` of the best; from equal masses on `K` points within `N log K / (t + 1)`. | The same, masses above 0 at the start | `em_never_falls`, `em_rate`, `em_rate_equal` | `EM.lean` |  |
| Theorem 5 | For one lifetime each innermost interval has the same mass at every best answer, and a best answer has no mass elsewhere. | Ranges of ages; no truncation | `turnbull_unique`, `no_mass_outside`, `innermost_eq` | `MassesOnSets.lean` |  |
| Theorem 6 | Of all distributions there is a best one exactly if the Kaplan-Meier estimate is above 0 at every entry; then every distribution with that curve is one; at every best answer the share of those left that fails at a failure age is `d / r`. | Failures at known ages and units still running, late entry | `kaplan_meier_iff`, `kaplan_meier_iff_plain`, `kaplan_meier_best`, `exists_kaplan_meier`, `best_shares`, `lik_near`, `lik_lt_of_no_best` | `KaplanMeier.lean` |  |
| Theorem 7 | The same with causes and the Aalen-Johansen incidences. | Failures of one known cause each | `aalen_johansen_iff`, `aalen_johansen_best`, `exists_aalen_johansen`, `best_cause_shares` | `AalenJohansen.lean` |  |
| Theorem 8 | With several states, every process with the Aalen-Johansen transition probabilities is a best answer among all processes whose next move depends on the state and the time alone; and there always is one, with no condition. | Spells in the states, each given its state at its start: a move to another state at a known time, or still there; any entries, weights and ties | `aalen_johansen_states_best`, `exists_aalen_johansen_states` | `NonparametricStates.lean` |  |
| Theorem 9 | If every closed set that is not empty meets every window, there is a best answer; and masses with a likelihood of `d > 0` or more are a closed and bounded set, on which every window has a mass above some number above 0. | Any supports in any windows | `exists_windowBest`, `level_compact` | `Windows.lean` |  |
| Theorem 10 | There is no best answer exactly if some gap lies in a support that is wholly before another support; if there are gaps and none of that kind, there are two best answers. | Late entry, any censoring | `late_no_best_iff`, `late_not_unique` | `WindowsOneSided.lean` |  |
| Theorem 11 | There is a best answer exactly if in every block every closed set of failures that is not empty meets every window of the block; and only one exactly if there is one block. | Failures at known points, any windows | `exact_windowBest_iff`, `exact_unique_iff`, `exact_proportional` | `ExactWindows.lean` |  |
| Theorem 12 (i) | After any number of the page's steps the upper bounds of the likelihood are the same. | Any supports in any windows, on finitely many pieces | `leave_out_bound` | `NonparametricLeaveOut.lean` |  |
| Theorem 12 (ii) | If the new rows have no best answer, neither have the old. | The same | `leave_out_none` | `NonparametricLeaveOut.lean` |  |
| Theorem 12 (iii) | If the new rows have one, so have the old, provided that each old support holds the support of a new row, or a piece that lies in no window of an old row whose support is less than its window. | The same | `leave_out_some` | `NonparametricLeaveOut.lean` |  |
| Theorem 12 (iv) | The old rows have none if some row with its support equal to its window has it on pieces of which each lies in a window, and none in a support, of the rows whose support is less than their window. | The same | `leave_out_never` | `NonparametricLeaveOut.lean` |  |
| Theorem 13 | With `v = 1` the page's rows have no best answer, with `v = 30` they have one. | The page's four rows on four pieces | `counts_decide_none`, `counts_decide_some` | `NonparametricFourPieces.lean` |  |
| Theorem 14 (i) | Masses with no slope above 0 are a best answer, and every peak is one. | Windows open on one side, supports that are runs of pieces | `one_sided_flat_best`, `one_sided_top_best` | `NonparametricOneSided.lean` |  |
| Theorem 14 (ii) | Any numbers `y` that meet the page's condition give a ceiling, `sum n g(y)`; and what the code does to `y` makes them meet it. | The same | `one_sided_ceiling`, `one_sided_scaled` | `NonparametricOneSided.lean` |  |
| Theorem 14 (iii) | At the masses of (i) the odds of living past the support meet the condition, and the ceiling is the likelihood. | The same | `one_sided_odds_meet`, `one_sided_ceiling_eq` | `NonparametricOneSided.lean` |  |
| Theorem 15 | Every peak is a best answer; and in one block no masses are better by more than the page's sum over the pieces. | Failures at known pieces, any windows; for the ceiling runs of pieces | `exact_top_best`, `exists_row_across`, `exact_ceiling` | `NonparametricExactPeaks.lean` |  |
| Theorem 16 | The page's first masses are a peak, higher than all others near them, and its second masses are better. | The page's 19 units on four pieces | `two_peaks` | `NonparametricFourPieces.lean` |  |
| Theorem 17 | A step of the EM with truncation never falls (any windows); under the page's conditions the likelihood goes to its highest value, and every limit of the masses is a best answer. | Windows open on one side, or failures at known pieces; the condition of Theorem 9; masses above 0 at the start | `window_em_never_falls`, `window_em_converges` | `NonparametricWindowEM.lean` |  |
| Theorem 18 | There is always a best mean function, and no lower peak; with no events 0 is a best one. | Panel counts, both likelihoods | `exists_panelBest`, `panel_no_lower_peak`, `zero_panelBest`; that it is 0 until every last inspection: `no_events_zero` | `PanelCounts.lean`, `NonparametricPanelOnly.lean` |  |
| Theorem 19 | From any fit, a ceiling for every mean function. | The same | `panel_ceiling`, `panel_best_of_gain` | `PanelCounts.lean` |  |
| Theorem 20 | Two best mean functions are the same at both ends of the run of each count that is not 0, and at each unit's last inspection; for the pseudo-likelihood at every inspection. | Units with their inspections and weights | `mle_best_only`, `pseudo_best_only` | `NonparametricPanelOnly.lean` |  |
| Theorem 21 | For the pseudo-likelihood the isotonic regression of the mean counts is a best mean function. | The same | `isotonic_panelBest` | `PanelCounts.lean` | That pooling gives the isotonic regression, in finitely many steps |
| Theorem 27 | A piece that costs nothing leaves no best answer. | Any supports in any windows | `no_windowBest_of_free` | `Windows.lean` |  |
| Theorem 28 (i) | The condition of Theorem 9 holds exactly if there is no stable run. | Runs | `closed_iff_no_stable` | `WindowBlocks.lean` |  |
| Theorem 28 (ii) | There is a best answer exactly if each block has one; with two blocks or more there is another. | Any supports in any windows | `windowBest_iff_blocks`, `not_unique_of_blocks` | `WindowBlocks.lean` |  |
| Theorem 32 (i) | After the page's steps, under its condition, there is more than one best answer if the pieces left come in two groups, no window of a row left holding pieces of both. | Any supports in any windows, on finitely many pieces, that have a best answer | `others_of_groups` | `NonparametricOthers.lean` |  |
| Theorem 32 (ii) | And there is more than one if some free piece has another in its class. | The same | `others_of_class` | `NonparametricOthers.lean` |  |
| Theorem 33 | Of the cumulative hazards that rise at the failure ages alone, Nelson and Aalen's is the only one that expects, up to every failure age, as many failures as were seen. | Failures at known ages and units still running, late entry | `nelson_aalen_balance` | `NelsonAalen.lean` |  |
| Theorem 34 | It makes the Poisson form of the likelihood highest; any other hazard that is as high has the same steps at the failure ages. | The same; beside any measure on the ages, also one that is not finite | `nelson_aalen_poisson_any`; for finite ones `nelson_aalen_poisson`, `poisson_shares` | `NonparametricAnyHazard.lean`, `NelsonAalen.lean` |  |
| Theorem 35 | Kaplan-Meier's curve is nowhere above Fleming-Harrington's, nor that above Nelson-Aalen's; without ties the last two are the same; and how far apart the first and the last can be. | The same | `km_le_fh`, `fh_le_na`, `fh_eq_na`, `na_sub_km_le` | `NelsonAalen.lean` |  |
| Theorem 36 | Nelson and Aalen's steps for tied failures pulled apart add to Fleming and Harrington's step. | The same | `fleming_harrington_pulled_apart` | `NelsonAalen.lean` |  |
| Theorem 37 (a) | Where failures happen at set times, Nelson and Aalen's sum is on average the sum of the chances to fail, each times the chance that somebody is at risk. | The number that fail binomial, given how many are at risk | `nelson_aalen_mean`, `nelson_aalen_mean_sum` | `HazardAverages.lean` |  |
| Theorem 37 (b) | Where ties come from rounding, Fleming and Harrington's is on average the cumulative hazard, less the integral of the chance that nobody is left; and Nelson and Aalen's step is too low. | The same | `fleming_harrington_mean`, `fleming_harrington_mean_less`, `fleming_harrington_mean_sum`, `rounded_nelson_aalen_low` | `HazardAverages.lean` |  |
| Theorem 38 | With the chance 1 Nelson and Aalen's estimate at the `i`-th failure is the mean of the cumulative hazard there, and both are `1 / n + 1 / (n - 1) + ...`, with `i` terms. | Independent lives with one continuous distribution, all followed to their failure | `nelson_aalen_followed` | `NonparametricFollowed.lean` |  |
| Theorem 39 | Fleming and Harrington's step is the only one that is `1 / r` for one failure and stays the same in all if one of the tied failures is put just before the others. | Whole numbers at risk | `fh_step_only` | `FlemingHarrington.lean` | Numbers at risk that are not whole |
| Theorem 40 | With `n` units that enter at `m` ages the curve is at least `exp(-m (1 + 1/2 + ... + 1/n))`, so at least `1 / (e n)^m`; and at least `exp(-D)`. | Units of weight 1 | `fh_above_zero`, `fh_above_zero_plain`, `fh_above_failures` | `FlemingHarrington.lean` |  |
| Theorem 41 | With more and more units Kaplan-Meier's and Fleming-Harrington's reliability go to the true one, and Nelson-Aalen's to a larger one. | The number that fail binomial, given how many are at risk | `reliability_limits`, `nelson_aalen_limit_larger` | `FlemingHarrington.lean` |  |
| Theorem 42 (a) | Over the whole curve Kaplan and Meier's mean squared error is `1 / (6 n)`, and Fleming and Harrington's is less by more than `0.82 / (6 n (2 n + 1))`. With `k` units left the estimates are `k / n` and `exp(H_k - H_n)`. | The same, any number of units | `fleming_harrington_error`; `kaplan_meier_left`, `fleming_harrington_left` | `NonparametricError.lean` |  |
| Theorem 42 (b) | At an age with the reliability `s`, `n^2` times the difference of the two goes to `(1 - s) (1 - 5 s) / 4`. | The same, `0 < s < 1` | `error_difference_limit` | `NonparametricError.lean` |  |
| Theorem 42 (c) | Of all estimates that depend on `k` alone `(k + 1) / (n + 2)` has the smallest error over the whole curve, `1 / (6 (n + 2))`, and it is the only one. | The same | `best_by_number_left` | `NonparametricError.lean` |  |

### nonparametric_g

What was tried and found: [`notes/nonparametric_g.md`](notes/nonparametric_g.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 22 | The best answers are a bounded set, not empty, exactly when no direction puts every unit that had counted an event level with or ahead of all inspected then or later; with one, no best answer is alone; and there is none if a unit without an event is behind all that had one. | Any units, each with its own inspections, counts and covariates; both likelihoods (`how`). | `slopes_bounded_iff`, `slopes_ray_of_ahead`, `slopes_none_of_behind` | `NonparametricSlopesExist.lean` |  |
| Theorem 23 | Between two answers the likelihood is at least the weighted geometric mean of theirs; every peak is a best answer; the log of the highest likelihood at given coefficients is concave in them. | The same. | `slopes_log_concave`, `slopes_better_near`, `slopes_peak_best`, `slopes_highest_concave` | `NonparametricSlopesPeaks.lean` |  |
| Theorem 24 | The slope from a mean function that is `ε` short differs from a true slope by at most `√(2 ε Q) + 2/3 ε V`. | The same. | `slopes_slope_error` | `NonparametricSlopesError.lean` |  |
| Theorem 25 | From slopes at the fit and around it, each with an error: a best answer exists, none is much above the fit, and the best coefficients are near. | The same. | `slopes_fit_in_hand` | `NonparametricSlopesInHand.lean` |  |
| Theorem 26 (i) | With late entry a best answer is the only one exactly when the arrows lead from every end to every other. | Any censored rows whose windows run to the last piece, with any weights above 0. | `late_only_iff` | `NonparametricLateOnly.lean` |  |
| Theorem 26 (ii) | Two kinds of pieces have a slope below 0 at every best answer. | Any supports in any windows. | `late_slope_neg_of_window`, `late_slope_neg_of_better` | `NonparametricLateOnly.lean` |  |
| Theorem 26 (iii) | The same supports and windows have one best answer with one count and many with another. | The page's three kinds of rows. | `late_counts_decide_one`, `late_counts_decide_many` | `NonparametricLateOnly.lean` |  |
| Theorem 29 | The ceiling of a box. | Any rows, in all the pieces or in one of finitely many windows. | `boxes_ceiling`, `boxes_tops_zero`, `boxes_tops_ceiling` | `NonparametricBoxes.lean` |  |
| Theorem 30 | Near the fit nothing is higher than it by more than the greatest slope. | The same. | `boxes_near_fit` | `NonparametricBoxes.lean` |  |
| Theorem 31 | (i) no masses are above the greatest ceiling; (ii) there is a best answer; (iii) the least a row's ratio can be. | The same. | `boxes_all`, `boxes_best`, `boxes_ratio` | `NonparametricBoxes.lean` |  |

### normal_direct

What was tried and found: [`notes/normal_direct.md`](notes/normal_direct.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | With `h = φ(v)/Φ(v)` and `m = v + h`: `m > 0`, `ψ' = -h`, `0 < ψ'' = h m < 1`, `0 < m' < 1`, and the slope of `log ψ''` is between `-m` and 0. | - | `normal_up_to` | `NormalDirectLaw` |  |
| Lemma 2 | The slopes of `f`, `p₁`, `p₂`, `e₁`, `e₂` where the two points move; the second slope of `f`; and `e₁, e₂ > 0`, `0 < s² ≤ e₁², e₂²`. | - | `normal_between_slopes`, `normal_between_bend`, `normal_between_sizes`; that `z̄` is the mean and `s²` the variance: `mid_is_mean`, `spread_is_variance` | `NormalDirectLaw` |  |
| Theorem 1 | Minus the log-likelihood is convex in `(b, a)`, `b > 0`; strictly, with one best answer at most, where the rows determine the unknowns. | any rows, weights, no truncation | `normal_convex`, `normal_one_best`, `lognormal_one_best`; the page's words for "determine": `normal_determine_iff` | `NormalDirectRows`, `NormalDirectVerified` |  |
| Theorem 2 | From any start with `b > 0` the halved Newton steps go to the best answer; from some step on the whole step is taken and each distance is at most a constant times the square of the one before. | any rows with a failure at a known age or between two, that determine the unknowns and have a best answer | `normal_newton`, `lognormal_newton` | `NormalDirectVerified` |  |
| Lemma 3 | For a unit that failed between two ages the logs of its three weights fall by at most `5 M t` on a way of the length `t`, `12 M t ≤ log 2`. | one that failed between two ages | `normal_range_slow` | `NormalDirectRange` |  |
| Theorem 3 | One look with `u = λ Λ ≤ 1/2` shows that there is one best answer, how far below it the log-likelihood is at the most, and how far off it is. | any rows, weights, no truncation | `normal_verified`, `lognormal_verified` | `NormalDirectVerified` |  |
| Corollary 1 | The same with some ranges taken as still running at the first age or failed by the second: there is a best answer, and none is higher than by `g + δ`. | any rows, weights, no truncation | `normal_verified_far`, `lognormal_verified_far` | `NormalDirectVerified` |  |

### normal_direct_any

What was tried and found: [`notes/normal_direct_any.md`](notes/normal_direct_any.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The unknowns | Minus the log-likelihood is `F(k, h)`, `k = 1/σ²`, `h = μ/σ²`; the slopes of `A` along a direction are the mean, the variance and the third central moment of `T`; the variance is above 0, so `F` is strictly convex. | failures in any windows, weights | `normal_win_eq`, `window_slopes` with `var_eq` and `cum_central`, `window_var_pos`, `winFall_smooth`; one best answer at most: `normal_win_one_best`, `lognormal_win_one_best` | `NormalDirectAnyRows`, `NormalDirectAnyWindow` |  |
| Lemma 1 | For a law with a log-concave density on an interval and a polynomial `T` of degree 2 at most, `E abs(T)³ ≤ 1620 (E T²)^(3/2)`. | - | `third_from_second` | `NormalDirectAnyMoment`, `NormalDirectAnyLaw` |  |
| Theorem 1 | One look with `u = λ Λ ≤ 1/2` and `t* √((H⁻¹)_kk) < k` shows that there is one best answer, how far below it the log-likelihood is at the most, and how far off it is. | failures in any windows, weights | `normal_win_verified`, `lognormal_win_verified` | `NormalDirectAnyRows` |  |
| Theorem 2 | If there is a best answer the climb goes to it from any start with `k > 0`; the lower end is found in finitely many tenths; from some step on whole steps are taken, and each distance is at most a constant times the square of the one before. | failures in any windows, weights, that have a best answer | `normal_win_climb`, `normal_win_lower_end`, `lognormal_win_climb` | `NormalDirectAnyClimb` |  |

### number_of_peaks

What was tried and found: [`notes/number_of_peaks.md`](notes/number_of_peaks.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 (a) | At most countably many strict peaks, and tops of at most countably many values. | any function | `numberOfPeaks_countable` | `NumberOfPeaksBound` | – |
| Lemma 1 (b) | A continuous `ℓ` is constant on each flat top, and a strict peak is one by itself. | any function | `numberOfPeaks_flat` | `NumberOfPeaksBound` | – |
| Lemma 2 | A function with definable slopes is definable. | – | `numberOfPeaks_primitive` | `NumberOfPeaksPrimitive` | Rests on (K4), as `RolleClosed` |
| Lemma 3 | `Φ` is definable. | – | `numberOfPeaks_normal` | `NumberOfPeaksFunctions` | **`Φ_n` for `n ≥ 2`**; rests on (K3), (K4) |
| Theorem 1 | One number bounds the strict peaks and the flat tops for all data. | all, any function that is definable | `numberOfPeaks_bound` | `NumberOfPeaksBound` | Rests on (K1), a hypothesis |
| Theorem 2, closure | Sums, products, quotients, one in another, inverses and highest values of definable functions are definable. | – | `numberOfPeaks_arith`, `numberOfPeaks_finite`, `numberOfPeaks_comp`, `numberOfPeaks_inverse`, `numberOfPeaks_highest` | `NumberOfPeaksFunctions` | – |
| Theorem 2, 1 | `e^x`, `log x` and `x^a`. | – | `numberOfPeaks_exp` | `NumberOfPeaksFunctions` | Rests on (K3) |
| Theorem 2, 2 | `Γ` and `B`. | – | `numberOfPeaks_gamma` | `NumberOfPeaksFunctions` | Rests on (K3) |
| Theorem 2, 3 | `Φ` and its inverse. | – | `numberOfPeaks_normal` | `NumberOfPeaksFunctions` | **`Φ_n` for `n ≥ 2`**; rests on (K3), (K4) |
| Theorem 2, 4 | The incomplete Gamma and Beta functions with their shapes held. | – | `numberOfPeaks_incomplete` | `NumberOfPeaksFunctions` | Rests on (K3), (K4) |
| Theorem 2, 5 | The entries of `e^(t Q)`, for real eigenvalues. | visits | `numberOfPeaks_states` | `NumberOfPeaksMatrices` | Rests on (K3) |
| Theorem 2, 5, the models | The eigenvalues are real for two states, with no way back, in a row, and for groups of these. | visits | `numberOfPeaks_two`, `numberOfPeaks_onward`, `numberOfPeaks_row`, `numberOfPeaks_groups` | `NumberOfPeaksMatrices` | – |
| "A parameter that is a whole number" | At most as many whole `N` better than both neighbours as `h` has flat tops. | – | `numberOfPeaks_whole` | `NumberOfPeaksBound` | – |
| Theorem 3 (a), (b), (c) | An analytic `ℓ` has finitely many strict peaks in a closed and bounded part, above a level, and as good as the best. | given data | `numberOfPeaks_compact`, `numberOfPeaks_high`, `numberOfPeaks_best` | `NumberOfPeaksAnalytic` | Rests on (K1), (K5) |
| Theorem 4 | Three units at two visits, three states in a circle: a strict peak at `a = b = c = s_j`. | visits | `numberOfPeaks_circle`, `numberOfPeaks_infinite` | `NumberOfPeaksCircle` | – |

### offset_bounds

What was tried and found: [`notes/offset_bounds.md`](notes/offset_bounds.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Proposition 1 | With `L > l` at two offsets, and between them where `ψ = v`, and a path in `R` to `θ*`, the bound on `ψ` is between `ψ(θ*)` and `v` | any space of members | `offset_bound_between` | OffsetBoundsFloors |  |
| Proposition 1, "the same holds" | The same without the lower offset | any space of members | `offset_bound_between_far` | OffsetBoundsFloors |  |
| Before and after Proposition 1 | `ψ(C)` is an interval; for the offset itself condition 1 at `v` is enough; `C` as a piece of the space of members is `C` as a piece of the set `R` | any row | `piece_interval`, `offset_bound_offset`, `piece_is_piece` | OffsetBoundsFloors, OffsetBoundsPast |  |
| "One number is left" | With the standard value at `t`, the location or the shape held, `L` is convex in the number that is left; the time of a share is `t` exactly where the standard value at `t` is the share's, and it is after the offset | any row | `one_number_left`, `quantile_held` | OffsetBoundsRows |  |
| Theorem 1 | A convex `f` with no second slope below `μ` on the disc and `\|g\| < μ r / 2` is at least `f(y₀) - \|g\|² / (2 μ)` everywhere | any convex set, in any number of dimensions | `floor_at_offset` | OffsetBoundsFloors |  |
| After Theorem 1 | The least second slope of a matrix is at least `λ - ε`; a unit still running adds 0 or more |  | `matrix_floor`, `running_left_out` | OffsetBoundsFloors, OffsetBoundsRows |  |
| Theorem 2 | The floor on a cell of offsets, whatever `x` | any `f` as there | `floor_on_cell` | OffsetBoundsFloors |  |
| After Theorem 2 | The two bounds of the last term; with that `T` the mixed slope at the middle is 0; the formulas for `F_ξξ`, `F_δξ` and `F_δδ`, row by row and for the terms in `N` | one row | `last_term`, `mixed_gone`, `row_slopes`, `count_slopes` | OffsetBoundsFloors, OffsetBoundsPast | How fast the floor comes up to the exact least ("it closes") |
| Lemma 1 | The floor under `L` at a far offset with the shape or the location held; both rise | any row | `far_shape_held`, `far_location_held`, `far_both_rise` | OffsetBoundsRows |  |
| After Lemma 1 | `e^(-0.9)` and `e^(-1.38)` are above the two suprema of each of the three laws, whose densities fall from 0 on |  | `far_numbers` | OffsetBoundsRows | The suprema themselves, to three digits |
| "A time that an offset can be past" | The standard value goes to minus infinity as the offset comes up to `t`; the upper bound holds with condition 2 asked for the offsets before `t` alone | any row | `past_limit`, `time_past` | OffsetBoundsPast |  |
| Lemma 2 | The floor under `L` at the offsets within `ε` below `t`, whatever `b` | any row | `near_time_held` | OffsetBoundsRows |  |
| Lemma 2, the number for `κ` | `1 + log σ - σ c₀ - log f₀(z + c₀)` will do for any `c₀` with `σ > 0` |  | `near_time_number` | OffsetBoundsRows |  |
| After Lemma 2 | The floor goes to infinity as `ε` goes to 0 | any row | `near_time_grows` | OffsetBoundsRows |  |
| Lemma 3 (a) | The slopes of `log P`, its second derivatives, as means and variance as well, and each is 0 or more | any law; for the means one whose log density has a continuous second derivative | `pair_slopes`, `pair_bends`, `pair_bends_nonneg`, `pair_mean_slope`, `pair_bend_mean` | OffsetBoundsPairs |  |
| Lemma 3 (b) | Which way `p₁`, `p₂` and `e` go with `z` and with `D` | any law | `pair_ways_z`, `pair_ways_D` | OffsetBoundsPairs |  |
| Lemma 3 (c) | `s₂ ≤ e ≤ s₁`, and `k_zz` between `min u - (s₁ - s₂)² / 4` and `max u` | as for (a) | `pair_between`, `pair_close` | OffsetBoundsPairs |  |
| After Lemma 3 | The second derivative of `log P` along a way, and for two ways at once; the distance between two times and its derivatives in both coordinates; `log P` of a Weibull and a LogLogistic |  | `pair_way`, `pair_distance`, `pair_log_forms`, `pair_two_ways`, `far_distance` | OffsetBoundsPairs, OffsetBoundsPast |  |
| Theorem 3 | Straight lines of places on the stretches of `q`, with `L ≤ l` along them, give a path in `R` to every member of `R` at the offset of the other end | any row | `path_to_end` | OffsetBoundsPath |  |
| After Theorem 3 | The ceiling on a cell; a unit still running that the offset passes is put at its most |  | `ceiling_on_cell`, `running_most` | OffsetBoundsPath, OffsetBoundsPast | How far the end is moved, and the `10^(-7)` |
| "An end that no member reaches" | In `(s, A, β)` `L` at `s > 0` is that of the member, and it is continuous at `s = 0` | any row | `far_is_member`, `far_continuous` | OffsetBoundsPath |  |
| Proposition 2 (a) | On `C` the offset has no lower bound, and `b` and `m` have no upper bound | any row | `far_end_no_bound` | OffsetBoundsPath |  |
| Proposition 2 (b) | On `C` `ψ` comes as near as one likes to its value at a place of the limit with `L ≤ l`, so the bound is between that and `v`; for the standard value at `t` and for the time of a share | any row | `far_end_value`, `far_end_std`, `far_end_quantile` | OffsetBoundsPath |  |

### offsets_mixtures

What was tried and found: [`notes/offsets_mixtures.md`](notes/offsets_mixtures.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 (a) | With the offset held the likelihood is that without one on the ages less the offset; a unit last seen running by the offset adds nothing | any row, any window | `offset_held`, `running_before_offset` | OffsetsMixturesHeld |  |
| Theorem 1 (b) | With a known hazard ratio above 0 the log-likelihood is concave in the `(a, b)` of the first page | any row, no window | `known_ratio_concave` | OffsetsMixturesHeld |  |
| After Theorem 1 | "So the other three statements are those of the family without the option": one best answer exactly where no single time explains every row, no other peak, and a climb converges to it | any row, no window | `known_ratio_one_best_iff`, `known_ratio_only_peak` (OffsetsMixturesHeld); `known_ratio_looked_iff`, `known_ratio_climb`, `known_ratio_climb_looked` | OffsetsMixturesRatio | Theorems 5 and 6 of the first page (the fit in hand) are in `FirstPageCeiling` for any concave function, so they need `known_ratio_concave` alone. `known_ratio_one_best_iff` asks for a failure or a range; running units and units found failed alone are `known_ratio_looked_iff` |
| After Theorem 1, BirnbaumSaunders | With a ratio it is concave in the coordinates in which it is without one | any row | `birnbaum_ratio_concave` | OffsetsMixturesHeld |  |
| After Theorem 1, InverseGaussian | With a ratio of 1 or more the log-likelihood is concave in `p = √λ`, `q = √λ / μ` | exact, running | `inverse_ratio_concave`, `inverse_running_concave` | OffsetsMixturesInverseRatio |  |
| Theorem 2 (a) | Exponential, Rayleigh: a highest point exactly where a unit was seen beyond the first failure, else no upper limit; it is the only peak | exact, running | `exponential_offset_one_peak`, `rayleigh_offset_one_peak` | OffsetsMixturesOnePeak |  |
| Theorem 2 (b), Exponential | The best offset is the first failure; there is a best answer exactly where the family without an offset has one there; the peaks; the level stretch before the first entry, lower than at the first failure | the rows and windows of the page | `exponential_offset_first`, `exponential_offset_peaks`, `exponential_offset_level`, `exponential_offset_lower` | OffsetsMixturesNoMemory |  |
| Theorem 2 (b), Gompertz | The same, a shape of any sign | exact, running, any late entry | `gompertz_offset_first`, `gompertz_offset_peaks`, `gompertz_offset_level`, `gompertz_offset_lower` | OffsetsMixturesGompertz |  |
| Theorem 2a | On an edge or a kink the slopes at two rates bound every member of the family | any concave function; the two families of Theorem 2 (a) | `offset_edge_gap`, `exponential_edge_gap`, `rayleigh_edge_gap` | OffsetsMixturesEdge | rounding |
| Theorem 3, first sentence | With the offset held the best `(mu, lam)` is one point and a unit's value there is `P(s)` plus a constant | exact, not all at one age | `inverse_held_best`, `inverse_offset_profile` | OffsetsMixturesInverse |  |
| Theorem 3 (a) | More than a third at the first age: no upper limit | the same | `inverse_offset_no_limit` | OffsetsMixturesInverse |  |
| Theorem 3 (b) | Less than a third: a highest point exactly where `P(s) >= P(0)` for some `s` in `(0, 1)` | the same | `inverse_offset_best_iff` | OffsetsMixturesInverse |  |
| Theorem 4 | `K` is the slope of `P`; the condition of (a) makes it fall to the first failure; (b) one turn at most on a cell with a sign of `K'`, there exactly where `K` changes sign | the same | `inverse_offset_slope`, `inverse_offset_second_slope`, `inverse_offset_falls_at_end`, `inverse_offset_cell`, `inverse_offset_gap` | OffsetsMixturesInverseHand | that the cells cover the range is computed for the data in hand |
| Theorem 5 | Weibull, LogNormal, LogLogistic, Gamma: no upper limit, so no best answer | any row that the theorem names | `offset_no_upper_limit`, `offset_no_best_answer` | OffsetsMixturesNoBest |  |
| (B) | A limit that is higher inside than on the rest of a compact set gives a local maximum in the end |  | `peak_of_limit` | OffsetsMixturesTwoParts |  |
| Theorem 6 | For every `K`: exact failures and `K` running units before the first, on which a Weibull, or a LogLogistic, has `K` peaks or more | whole counts, one running unit at each of `K` ages | `running_offset_many_peaks` | OffsetsMixturesPeakCount |  |
| Theorem 7 | LogNormal: `K` peaks or more on failures at `K + 2` ages | whole counts | `lognormal_offset_many_peaks` | OffsetsMixturesPeakCount |  |
| Theorem 7a | Weibull, LogLogistic: `K` peaks or more on failures alone | whole counts | `weibull_offset_many_peaks`, `loglogistic_offset_many_peaks` | OffsetsMixturesPeakCount | the two examples in the text are computed |
| After Theorem 3, `f = 1/3` | `P` has a finite limit at the first failure | exact | `inverse_third_limit` | OffsetsMixturesFinite | the page proves none of the four statements for it |
| Theorem 7b, Weibull, LogNormal, LogLogistic | Finitely many peaks; none where one age explains every row | exact, running from the first failure on, found failed after it | `three_finitely_many_peaks`, `three_smooth` | OffsetsMixturesFiniteThree, OffsetsMixturesAnalytic |  |
| Theorem 7b, Gamma and InverseGaussian | Finitely many peaks | exact, not all at one age; for an InverseGaussian other than a third at the first | `gamma_finitely_many_peaks`, `inverse_finitely_many_peaks` | OffsetsMixturesFinite |  |
| A LogNormal's peak, (1) | At each offset one best `(mu, sigma)`, which moves continuously | the rows of Theorem 5, not explained by one age | `lognormal_offset_one_best` | OffsetsMixturesLogNormal |  |
| A LogNormal's peak, (2) | The slope of the best log-likelihood is `S`, also where the offset passes the age of a running unit; the `n r` sum to 0 there, so `1 / w - 1 / (x1 - gamma)` can be used | the same | `lognormal_profile_slope`, `lognormal_level`, `lognormal_slope_near` | OffsetsMixturesLogNormal |  |
| A LogNormal's peak, (3) | Between a rise and a later fall there is a peak in all three parameters | the same | `lognormal_peak_between` | OffsetsMixturesLogNormal | that the fit finds every peak is not claimed |
| Before (B) | At each offset one best `(a, b)`, which moves continuously, and analytically where no running unit is passed; the peaks of the likelihood are those of the profile `P` | any row that Theorem 5 allows; for the analytic part the rows of Theorem 7b | `offset_one_best` (OffsetsMixturesLogNormal), `best_moves`, `peak_of_profile`, `profile_of_peak`; `best_analytic` (OffsetsMixturesAnalytic) | OffsetsMixturesProfile |  |
| Theorem 8 | A cell: one best answer near the line, and bounds on the slope and the second derivative of the best value | any function that is concave in its parameters | `cell_theorem`, `slope_on_cell`, `Cell.above_middle` | OffsetsMixturesCell | the numbers `m, k, B1, B2` for given data are computed. Not in Lean, and not computation: that the second slope of a row's log chance is monotone in `z` or a product of two monotone factors, from which its range on a cell is taken |
| The three charts, far | `y` is `log(1 + s d)/s` and `d` at `s = 0`, analytic through it on both sides, for a time of either side of the first failure while `1 + s d > 0`; `y, -y', y''` as means; each monotone in `s` | any row | `far_smooth`, `far_means`, `far_monotone` (OffsetsMixturesCharts), `far_chart` (OffsetsMixturesCover) | OffsetsMixturesCharts |  |
| The three charts, near | `y' = -ρ`, `y'' = ρ(1 - ρ)`, at most 1/4; `ρ` is monotone | any row | `near_slopes` | OffsetsMixturesCharts |  |
| The three charts, corner | The named terms; `y`, `y'`, `y''` for `e > 0`; `y` convex, highest at an end, at least `min(0, e1 log d)`; the bounds rise with `e` for `1/e >= 4`, `v/w <= 1/1000` | failures, units found failed or running after the first failure | `corner_is` (OffsetsMixturesCover), `corner_slopes`, `corner_range`, `corner_bounds_rise` | OffsetsMixturesCharts | the slopes at the edge `e = 0` itself: `Cell` asks for them from both sides, and in the corner they are there for `e > 0` alone |
| Theorem 9 | The bounds on the hazard of a running unit that the offset passes; its term only rises and is 0 once it is passed | the three laws | `passed_unit`, `passed_unit_rises` | OffsetsMixturesCover |  |
| After Theorem 9 | A cell with passed units: left out of the sums, their slopes added to the errors; the best value has its slope at every offset but the passing and is continuous there, so with one sign of the slope it rises or falls all over | any row of Theorem 5, any law | `passed_cell`, `best_slope_off`, `rises_past` | OffsetsMixturesPeaks | that the sign holds on given data is computed |
| Theorem 10 | The corner: the best log-likelihood rises all the way to the first failure | any row that Theorem 5 allows | `corner_rises` | OffsetsMixturesCover | that `A` bounds the slope on `(0, e1]` is Theorem 8 with its numbers computed; see the row on the corner for the edge `e = 0` |
| Theorem 11 | The three charts as one range; every peak of the likelihood, in the offset and `(a, b)` together, is on a cell that rises at its start and falls at its end, exactly one on each; and how far a fit can be below the highest. Nothing is asked at a joint but the sign, so a joint can be at the age of a passed unit | any row that Theorem 5 allows; cells of Theorems 8 and 9 | `every_peak_of_the_likelihood`, `corner_end` (OffsetsMixturesPeaks), `every_peak_known`, `below_highest_peak` | OffsetsMixturesCover | that cells cover the range on given data is computed |
| A Gamma on exact failures (end of the section on the cover) | At a given offset `log k - ψ(k) = D` and the rate `k / A` are best, and only they; the slope in the offset is `k / A - (k - 1) / H`, above 0 exactly where `J > 0`; a peak has `J = 0` | exact, not all at one age | `gamma_held_best`, `gamma_offset_slope`, `gamma_slope_sign`, `gamma_peak`, `gamma_peak_zero` (OffsetsMixturesGamma), `gamma_slope_J` | OffsetsMixturesGammaEnd |  |
| The same, `Λ` | Its slope is between `1/12 - τ²/40` and `1/12`; `ψ'(k) < 1/k + 1/(2k²) + 1/(6k³)`; so the slope of `J` |  | `lambda_slope`, `psi_slope_bounds`, `ell_facts`, `log_gamma_is` (OffsetsMixturesDigamma), `gamma_J_slope`, `gamma_cell` | OffsetsMixturesGammaEnd | that the cells cover the range is computed |
| The same, next to the first age | Where `v / A` and `H / A` are at most `f / 4`, and so from there on, `D - l(1/τ)` rises with `-log v` by more than `f / 4`, and there is no peak | the same | `gamma_near_first`, `gamma_no_peak_near_first`, `gamma_near_exists` | OffsetsMixturesGammaEnd |  |
| Theorem 12 (a) | No further part gains more than `s`: no mixture is more than `s` better | any row of the four families | `mixture_ceiling`, `rate_mixture_ceiling` | OffsetsMixturesParts, OffsetsMixturesRates |  |
| Theorem 12 (b) | The condition at the two ends gives a most likely mixture | the same | `best_mixture_exists`, `rate_best_mixture_exists` | OffsetsMixturesParts, OffsetsMixturesRates | the bound `s` from a cover is computed |
| Theorem 13 | For every `K`: `K` failures on which two Exponentials, or Rayleighs, have `K - 1` peaks or more; and Geometrics (the remark) | exact | `exponential_mixture_many_peaks`, `rayleigh_mixture_many_peaks`, `geometric_mixture_many_peaks` | OffsetsMixturesTwoPeaks |  |
| Theorem 14 | With an exact failure two parts or more have no upper limit, so no best answer | any row | `mixture_no_upper_limit`, `mixture_no_best` | OffsetsMixturesScale |  |
| Theorem 15 | For every `K` of 3 or more: `2 K` failures on which two such laws have `K` peaks or more | exact | `pairs_many_peaks` | OffsetsMixturesPairPeaks |  |
| Theorem 16 | One place with a slope of 0 near the fit, a peak, and the fit is below it by at most `g^2 / (2 (1 - K r))` | any function with three continuous derivatives | `peak_beside_fit`; the theorem of Banach that it quotes: `along_two` | OffsetsMixturesBeside, OffsetsMixturesThird |  |
| "The number K" after Theorem 16 | The third derivative of a row, how far a part can grow, and the bounds for the three laws | exact, running, found failed | `mix_first`, `mix_third`, `mix_third_le`, `part_grows`, `normal_third`, `logistic_third`, `smallest_derivatives`, `smallest_third` | OffsetsMixturesThirdRow | that the numbers are summed for the data in hand |
| Theorem 17 (a) | LogNormal, Weibull, LogLogistic, Gamma: a highest point where no coefficients explain every failure; an Exponential always | exact, running, any covariates that span | `cured_best_exists`, `cured_exponential_best_exists` (OffsetsMixturesCured), `cured_gamma_best_exists` | OffsetsMixturesCuredGamma |  |
| Theorem 17 (b) | Else no upper limit | the same | `cured_no_limit` (OffsetsMixturesCured), `cured_gamma_no_limit` | OffsetsMixturesCuredGamma |  |
| Theorem 18 (a), (b) | Every unit failed: the best share is 1. The `n w` of the running units sum to more than the failures: no best point has the share 1 | exact, running | `share_all_failed`, `share_below_one` (OffsetsMixturesShare), `cured_all_failed`, `cured_share_below_one`, `gamma_share_below_one` | OffsetsMixturesShareLaws |  |
| Theorem 18 (c) | The ceiling `U`; where its highest value is at most the failures' weight, a best point with the share 1 | exact, running | `share_ceiling`, `upper_concave`, `share_one_best` (OffsetsMixturesShare), `lognormal_share_one`, `gamma_share_one`, `exponential_share_one` | OffsetsMixturesShareLaws | that the condition holds is computed |

### quick_shapes

What was tried and found: [`notes/quick_shapes.md`](notes/quick_shapes.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 | If no member's log-likelihood is above `C` on the rows and one more unit of the weight `m`, still running at `t`, every member that the level allows has `log S(t) ≤ (C - h) / m`; and so with "found failed at" and `log F`. | every kind of row, any weights | `families_alive_le`, `families_failed_le`; where `C` is no more than is needed: `families_alive_end`, `families_failed_end` | `QuickShapesBounds` | Nothing. Of any set of laws. The numbers `C` are Theorems 6 and 11 of larger_families.rst, which are for any weights above 0. |
| Theorem 2 | With the members in parts and an `m_j ≥ 0` for each, for which no member of the part has `ℓ + m_j ψ ≥ h + m_j T`, none that the level allows has `ψ ≥ T`. | the same | `families_in_parts`; with a number `C_j` for each part `families_alive_lt`, `families_failed_lt`; the small shapes as a part `ggamma_small_part`, `expow_small_part` | `QuickShapesBounds` | Nothing. The parts need not be finitely many. |
| Theorem 3 | Where a power law `P` that stops at an age is at the level or above and another is above it, members that the level allows have a chance at `t` as near to `P`'s as one likes. | every kind of row, any weights | `ggamma_end_at_power`, `ggamma_end_at_pareto` (the reversed ages), `expow_end_at_power`; for any family `families_end_at_power`, `families_end_near`; the log-likelihood on the line between two power laws `power_line` | `QuickShapesFamilies`, `QuickShapesEnds` | Nothing. |
| Theorem 4 | If no member that the level allows has `S(t) ≥ 1 - p`, the age by which the share `p` has failed is before `t` in all; if none has `F(t) ≥ p`, after it. | the same | `families_quantile_lt`, `families_quantile_gt`; that there is one such age `families_quantile` | `QuickShapesBounds` | Nothing. |
| Theorem 5 | Every value of `S(t)`, and of a quantile, between those of two members with one shape that the level allows is that of a member it allows; and so between `P` and the best power law in Theorem 3. | the same | `families_no_gap`, `families_no_gap_quantile`; `ggamma_end_no_gap`, `ggamma_end_no_gap_pareto`, `expow_end_no_gap` and the same names with `_quantile` | `QuickShapesBounds`, `QuickShapesFamilies` | Nothing. Said of the values strictly between the two laws', and of `F(t)`, or `S(t)` for the Pareto laws: the one is 1 less the other. |

### recurrent_frailty

What was tried and found: [`notes/recurrent_frailty.md`](notes/recurrent_frailty.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The log of a cluster's integrated intensity is convex in the parameters | shared, causes | `recurrent_log_area_convex` | `RecurrentFrailtyData` | nothing |
| Theorem 1 | With a direction there is a higher point at the same law from every point, whatever the law | shared, causes | `recurrent_none_if_direction` | `RecurrentFrailtyData` | nothing |
| Theorem 1 | The same with a baseline of jumps | `RecurrentCoxFrailty` | `recurrent_cox_none_if_direction` | `RecurrentFrailtyFinite` | nothing |
| Lemma 2 | What a cluster adds is strictly concave in the log of its integrated intensity, for the three laws | any | `recurrent_gamma_bent`, `recurrent_lognormal_bent`, `recurrent_invGauss_bent` | `RecurrentFrailtyConcave` | that it falls is `psi_falls`; Prékopa's theorem is proved, not quoted |
| Lemma 3 | `J` is at most `m log m - m + log E[u^(n-m)]` | any law | `recurrent_J_bound` | `RecurrentFrailtyJ` | nothing |
| Lemma 4 | Without a direction the points that are as good as a given one are bounded, over laws with the same bounds of their tails | shared, causes | `recurrent_good_bounded` | `RecurrentFrailtyBounded` | that the laws have these bounds for `θ ≤ Θ` is `gamma_tails`, `lognormal_tails`, `invGauss_tails` of the other page |
| Lemma 5 | The events' part less `n_g log A_g` is bounded | shared, causes | `recurrent_rates_bounded` | `RecurrentFrailtyBest` | nothing |
| Theorem 2 | No direction, an event before the end of its window, something watched from age 0 for a power law: a best answer | shared; gamma, log-normal | `recurrent_shared_best` | `RecurrentFrailtyBest` | nothing |
| Theorem 3 | Every event at the last `v` of its cluster, and two events in one: no upper bound | shared; gamma, log-normal | `recurrent_gamma_unbounded`, `recurrent_lognormal_unbounded` | `RecurrentFrailtyUnbounded` | nothing |
| Theorem 4 | A best answer if and only if there is no direction | shared; inverse Gaussian | `recurrent_invGauss_iff` | `RecurrentFrailtyInvGauss` | nothing |
| Theorem 5, there is a highest value | A power law of which nothing is watched from age 0 has a highest point on `b >= 0` | shared, without the condition `b > 0` (`late`); three laws | `recurrent_late_highest` | `RecurrentFrailtyInvGauss` | that `L` is defined and continuous for every real `b` is `late_range` with `logLik_continuousOn` |
| Theorem 5, there is none | No best with `b > 0` where at every variance `L < E` on `b >= 0`, or a point with `b < 0` is higher than all of them | as above | `recurrent_late_none` | `RecurrentFrailtyInvGauss` | the supremum `E` on `b = 0` is taken to be finite |
| Theorem 6 | At a given variance no other point is flat, or as good, as the best | shared, causes; three laws | `recurrent_strictly_concave`, `recurrent_one_peak` | `RecurrentFrailtyConcave` | that there is a best one is `recurrent_best_bounded` with one law |
| Theorem 7 | Data with a strict peak at a variance of 0 and a higher one above 0 | the processes (`power` or not), a baseline of jumps, `pooled_rate` for rates; gamma | `recurrent_two_peaks_process`, `recurrent_two_peaks_cox`, `recurrent_two_peaks_rates` | `RecurrentFrailtyTwoPeaks` | the remark on Levin and Reeds |
| Theorem 8, first half | At a held variance a climb converges to the best answer from any start | shared, causes; three laws | `recurrent_climb_converges` | `RecurrentFrailtyClimb`, with `CountsEdges` | a baseline of jumps |
| Theorem 8, second half | With the data of Theorem 7 a climb can be held at the lower peak, in steps or continuous | as Theorem 7 | `recurrent_climb_held` | `RecurrentFrailtyClimb` | nothing |
| Lemma 6 | `ψ` and `J` of the gamma in closed form, the slope of `J`, and which way its parts go | gamma | `recurrent_gamma_adds`, `recurrent_gamma_J`, `recurrent_gamma_J_slope`, `recurrent_gamma_J_parts` | `RecurrentFrailtyUnbounded`, `RecurrentFrailtyJ` | the slope at `θ = 0` itself: its formula is `gammaJ'_zero`, but that it is the one-sided slope there is not said. "Falls" and "rises" are proved as "does not rise" and "does not fall" |
| Lemma 7 (a) | The slope of what a cluster adds in the variance; a bound on `V`; `J` rises from a variance of 0 by at most the integral of the page's rate | log-normal | `recurrent_lognormal_heat`, `recurrent_lognormal_second_ge`, `recurrent_lognormal_near_zero` | `RecurrentFrailtyHeat`, `RecurrentFrailtyNoVariance` | the integral in closed form; that `J` has a slope is not needed. Brascamp and Lieb's inequality is proved for this use, by parts |
| Lemma 7 (b) | `J` rises from a variance of 0 by at most the difference of the highest values of `F` | inverse Gaussian | `recurrent_invGauss_near_zero` | `RecurrentFrailtyBessel` | the equation of the best `B`, below the lemma |
| Lemma 8 | `0 < V <= m`; the slope of `log V` is at most 1 for the gamma, and that of `V` is bounded for the log-normal | gamma, log-normal | `recurrent_gamma_second`, `recurrent_lognormal_second` | `RecurrentFrailtyMoments` | nothing |
| Theorem 9, first form | One ceiling for every variance, from points whose slopes cancel | shared, causes; three laws | `recurrent_ceiling_of_slopes`, from `recurrent_ceiling` and `recurrent_has_slope` | `RecurrentFrailtySlope`, `RecurrentFrailtyCeiling` | every cluster has a window |
| Theorem 9, second form | The ceiling that is a plane in the variance too | shared, causes; log-normal, inverse Gaussian | `recurrent_ceiling_plane_of_slopes`, from `recurrent_ceiling_plane` and `recurrent_jointly_concave` | `RecurrentFrailtySlope`, `RecurrentFrailtySpread` | every cluster has a window |
| Theorem 10 | A best answer if and only if some source had an event | `pooled_rate`, rates | `recurrent_rates_iff` | `RecurrentFrailtyFinite` | nothing |
| Theorem 11 | A best answer if and only if some source had both, or every source had one trial | `pooled_rate`, probabilities | `recurrent_probabilities_iff` | `RecurrentFrailtyPooled` | nothing |
| Theorem 12, first half | At a given `θ` one mean is flat, and it is the best | probabilities | `recurrent_probabilities_one_peak` | `RecurrentFrailtyPooledCeiling` | nothing |
| Theorem 12, second half | Over the mean and `θ` there can be two peaks | probabilities | `recurrent_two_peaks_probabilities` | `RecurrentFrailtyPooledPeaks` | other data than the page's |
| Theorem 13 | The ceiling from one mean | probabilities | `recurrent_probabilities_ceiling` | `RecurrentFrailtyPooledCeiling` | nothing |
| Theorem 14 | The same as Theorem 2, with types of event | causes; gamma, log-normal | `recurrent_causes_best` | `RecurrentFrailtyBest` | nothing |
| Theorem 15 | A best answer if and only if there is no direction | `RecurrentCoxFrailty`; gamma, log-normal | `recurrent_cox_gamma_iff`, `recurrent_cox_lognormal_iff` | `RecurrentFrailtyFinite` | that the condition is that of `AndersenGill` |
| Theorem 16 | Nothing is more than `lambda^2` above a point near the best, and the best is within `2 lambda` | finite sums of exponentials; gamma, log-normal | `recurrent_near`, with `recurrent_gamma_tame`, `recurrent_lognormal_tame` | `RecurrentFrailtyNear` | the bound on `W` from the jumps' block, below Lemma 8; "The end" |
| Theorem 17 | Concave at a given variance; both forms of Theorem 9 | `Spline`: `SplineNHPP`, with or without covariates and a frailty; three laws, the second form without the gamma | `recurrent_spline_concave`, `recurrent_spline_ceiling`, `recurrent_spline_ceiling_plane` | `RecurrentFrailtySpline` | the paragraph after it, on fits with a best answer |
| Theorem 18 | No direction, an event before the end of its window, something watched from age 0 for a power law: a best answer, with both variances finite | the nested model, `nestedLogLik`; gamma, gamma | `recurrent_nested_best` | `RecurrentFrailtyNestedBest` | every item has a window |
| After Theorem 18 | With one variance 0 it is the shared model | nested | `recurrent_nested_no_cluster`, `recurrent_nested_no_item` | `RecurrentFrailtyNested` | the two peaks |
| After Theorem 18 | At given variances the log-likelihood is concave, so tangent planes whose slopes cancel give a ceiling | nested | `recurrent_nested_concave`, `recurrent_nested_planes` | `RecurrentFrailtyNestedBetween`, `RecurrentFrailtyNestedLarge` | that there are slopes is a hypothesis of the second |
| Theorem 18, its two bounds | As numbers, at each variance of the items and of the clusters, whatever the other is | nested | `recurrent_nested_large` | `RecurrentFrailtyNestedLarge` | nothing |
| Lemma 9 | `P` less `c` for each factor is convex in the inverse variances; in a cell `P` is at most its corners and the two terms | nested | `recurrent_nested_between_convex`, `recurrent_nested_between`, with `gammaC_chord`, `digamma_hasDerivAt` | `RecurrentFrailtyNestedBetween`, `RecurrentFrailtyDigamma` | the integral for `F' - 1 / a`: it is a series there, from which it falls |
| Lemma 10 | Next to a variance of 0: `n kappa(delta)`, with `kappa` above 0 and going to 0 | nested | `recurrent_nested_next`, `recurrent_nested_kappa` | `RecurrentFrailtyNestedBetween` | both variances at once is the first part used twice |
| Theorem 25 | Where no best variance is 0 the splitting into cells ends, for every `epsilon`, and what it shows is so | nested | `recurrent_nested_cover`, `recurrent_nested_cell`, `recurrent_nested_settled`, `recurrent_nested_tails` | `RecurrentFrailtyNestedCover` | cells are split into four equal ones; the integration and rounding |
| Theorem 19 | As Theorem 2, where an event is before the last `v` watched in its cluster and the covariates stay in a cluster | shared; gamma, log-normal | `recurrent_cluster_best` | `RecurrentFrailtyBest` | nothing |
| Theorem 20 | `T` is reached and above 0; a best answer if and only if some point reaches `B`; below `B` where every window is from age 0 and each `I_g = 1` | the data `Ends`; gamma | `recurrent_least_reached`, `recurrent_least_pos`, `recurrent_ends_ceiling` (the bound (*)), `recurrent_ends_gamma_iff`, `recurrent_below_limit` | `RecurrentFrailtyEnds`, `RecurrentFrailtyLimit` | "Without covariates `T` is the sum of `(v_g - v_0)_+`" |
| "In the fit" of Theorem 20 | From a variance on that meets the page's conditions, with a `T'` not below `T`, the likelihood is below `B`; with the ceilings up to there, there is no best | `Ends`; gamma | `recurrent_ends_tail`, `recurrent_ends_tail_fresh`, `recurrent_ends_refused` | `RecurrentFrailtyRunsOff` | how the code finds the best slope, and rounding |
| Theorem 21 | The Normal regression of the ends has a supremum `B`; a best answer if and only if some point reaches it | the data `Ends`; log-normal | `recurrent_ends_lognormal_iff` | `RecurrentFrailtyNormalLimit`, with `RecurrentFrailtyGumbel` and `RecurrentFrailtyRegress` | nothing |
| Theorem 22 | No covariates, each cluster one event and one window from age 0 on a power law, ends not all the same and skewed to the left: a best answer | `Ends`; log-normal | `recurrent_skewed_best`, with `central_three` | `RecurrentFrailtySkew` | the size of `L - B` next to `B`; that the third central moment is `-2 zeta(3)` (that it is below 0 is proved) |
| Theorem 23 | The four suprema of the page, and a best answer if and only if some point reaches the larger of `P1 + N` and `P0 + Lambda` | `JointFrailty` with a log-normal frailty, every terminal event seen, from age 0, no covariates (`Joint`) | `recurrent_joint_iff` | `RecurrentFrailtyJointLimit`, with `RecurrentFrailtyMix` and `RecurrentFrailtyJoint` | nothing |
| Theorem 24 | Counts that spread more than Poisson counts about their regression on the ages: some point of the model is above `B`, and there is a best answer but for the case of the page | `Joint` | `recurrent_joint_above`, `recurrent_joint_best` | `RecurrentFrailtyJointBest`, `RecurrentFrailtyJointCounts` | the size of `L - B` next to `B` |
| After Theorem 24 | `E[z given y]` is strictly monotone, and with partial sums of one sign, not all 0, the slope is not 0. So what the package asks for is enough | `Joint` | `recurrent_joint_slope`, `recurrent_joint_counts` | `RecurrentFrailtyJointCounts` | nothing |
| Theorem 26 | For every `K` there are data without covariates with `K` peaks or more at variances above 0: `K` ranges of the variance, one after the other, each with a highest point inside and everything at its ends lower (`ManyPeaks`); for probabilities `K` compact sets apart from each other with everything on their edges lower (`ManyHills`) | the processes (`power` or not) with three laws; a baseline of jumps; `pooled_rate` for rates and for probabilities | `recurrent_many_peaks_process`, `recurrent_many_peaks_cox`, `recurrent_many_peaks_rates`, `recurrent_many_peaks_probabilities` | `RecurrentFrailtyManyPeaks`, `RecurrentFrailtyManyTrials`, with `RecurrentFrailtyManyLimit` and `RecurrentFrailtyMany` | "uniformly": the limit is proved at each place, and concavity in the level does the rest |
| Theorem 27 | Given Khovanskii's theorem, the likelihood has at most `1 + 3 (n + 3) (n + 13)^(2 G + 2) 2^((G + 1)(2 G + 1))` peaks, for `G` different exposures and at most `n` events in a cluster | counts in exposures, gamma frailty (`rateLik`); with or without events | `recurrent_peaks_ceiling`; its steps `countChain_chain`, `slopes_plane`, `strict_peaks_in_the_plane`, `strict_of_peak` | `RecurrentFrailtyPeakCount`, `RecurrentFrailtyChain`, with `RepairPfaff`, `RepairPfaffAges` and `RepairSard` | Khovanskii's theorem, which the page quotes: it is not proven, but a hypothesis with a name and its number (`KhovanskiiNumber`), for two equations in the plane. No code uses Theorem 27 |

### regressions

What was tried and found: [`notes/regressions.md`](notes/regressions.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 of the first page | The log of the chance of a range is concave in its ends, strictly but for the same range, and so are those of the two one-sided chances. | any law | `Law.logRange_strict`, `Law.strictConcave_logF`, `Law.strictConcave_logS` | `RegressionsLaw.lean` |  |
| Lemma 2 of the first page | The density, and the chance to be further out, are below a constant times `exp (-B \|w\|)`. | any law | `Law.far_out`, `Law.F_far` | `RegressionsLaw.lean` |  |
| The table of Part 1 | The likelihood of each model is `lik` of its law at `(b, a, γ)`, less a constant, and the parameters are one-to-one and smooth both ways. | all four kinds; counts from 1 for `PH(DiscreteWeibull)` | `weibullPH`, `weibullAFT`, `gumbelPH`, `discreteWeibullPH`, `lognormalAFT`, `loglogisticAFT`, `loglogisticPO`, `logisticPO` | `RegressionsModels.lean` |  |
| Theorem 1 | With (R) and an exact failure or a range with two finite ends there is a best answer exactly if there is no way out. | all four kinds | `line_best_iff`; for the models `Tied.model_best_iff` | `RegressionsBest.lean`, `RegressionsModels.lean` |  |
| Theorem 2 | The log-likelihood is concave, strictly if there is no way out, and the highest point is the only one and the only place where the slope is 0. | all four kinds | `line_concave`, `line_strictConcave`, `line_one_best`, `line_flat_best`; `Tied.model_one_best`, `Tied.model_flat_best` | the same |  |
| Theorem 3 | Every unit looked at once: with a way out no single best answer; without one a single best flat law, and a single best answer exactly if the slope `S` in `b` there is above 0. | units found failed or still running | `looked_none_single`, `looked_flat_best`, `regression_looked_best_iff`; `Tied.model_best_iff_looked` | `RegressionsLooked.lean`, `RegressionsModels.lean` | (R) is not needed |
| Corollary 1 | In groups there is a single best answer exactly if every group has both kinds, in some group an earlier failure than a running unit, and the sum of `N φ(w) (ū - v̄)` is above 0. | units found failed or still running; covariates that only name groups (`OnlyGroups`, which `only_groups_of_rank` gives from (R) and one group more than covariates) | `looked_groups`, `looked_groups_terms` | `RegressionsLooked.lean` | The table of examples after it; the two kinds of way out in words, after the Definition |
| Theorem 4 | A climb (any matrices with eigenvalues between two numbers, halved steps) gets to the best answer: from any start with `b > 0`, or for Theorem 3 from any above the best flat law; and in the model's own parameters. | as in Theorems 1 and 3 | `line_climb`, `looked_climb`, `line_climb_own`; `Tied.model_climb`; for any function `regression_climb_converges`, `climb_other_parameters`; that the halving stops `regression_halving_stops` | `RegressionsClimb.lean`, `RegressionsClimbs.lean`, `RegressionsModels.lean` |  |
| Theorem 5 | Where the slopes at some places mix to 0, the mix of the tangents is a ceiling. | all four kinds, any number of places | `regression_ceiling` | `RegressionsBest.lean` |  |
| Theorem 6 | With `b` known and (R) the log-likelihood is strictly concave, there is a best answer exactly if there is no way out with `s = 0`, the only one, and a climb gets to it from any start. | all four kinds | `held_strictConcave`, `held_best_iff`, `held_climb`; for the models `Held.held_model_best_iff`, `Held.held_model_climb` with `exponentialPH`, `exponentialAFT`, `rayleighPH`, `rayleighAFT`, `geometricPH` and the eight models above with their spread held (`…_held`) | `RegressionsBest.lean`, `RegressionsClimbs.lean`, `RegressionsHeld.lean` |  |
| Theorem 7 | The Gompertz's proportional hazards: strictly concave, a best answer exactly if there is no such direction, the only one, and a climb gets to it from any start. | failures and running units with late entry; a shape of either sign or 0 | `entry_strictConcave`, `entry_best_iff`; in `(shape, rate, β)` `gompertzPH_lik_eq`, `gompertzPH_best_iff`, `gompertzPH_climb` | `RegressionsGompertz.lean` |  |
| After Theorem 7 | The same without a shape, for a rising clock `q`: an Exponential and a Rayleigh with late entry. | the same | `clock_best_iff`, `clock_climb`; `exponential_entry_best_iff`, `rayleigh_entry_best_iff` | `RegressionsGompertz.lean` |  |
| Theorem 8 | Laws on the whole line whose scale the covariates move, by groups: strictly concave, a best answer exactly if there is no such direction, the only one; in plain words; and a climb gets to it. | all four kinds, ages of any sign, an exact failure in every group | `scaled_strictConcave`, `scaled_best_iff`, `scaled_best_iff_plain`; in `(mu, sigma, β)` `group_aft_best_iff`, `group_aft_climb`, `group_aft_ceiling`; the four laws `group_aft_laws` | `RegressionsScaled.lean` | A coefficient held at a value (the page: it multiplies each unit's age by a known number) |
| Units looked at at an age that the covariates give (after Corollary 1) | There is never a single best answer, however many units there are. | units found failed or still running | `looked_own_age` | `RegressionsLooked.lean` |  |
| Part 4, the rows left | The likelihood of the twelve models of Part 4 is `bentLik` at `(b, a, γ)`, less a constant, with the parameters one-to-one and smooth both ways. | all four kinds | `lognormalPO`, `weibullPO`, `middlePO` (`NormalPO`, `GumbelPO`, `PO(GumbelLEV)`), `lognormalPH`, `loglogisticPH`, `middlePH` (`NormalPH`, `LogisticPH`, `PH(GumbelLEV)`); `exponential_is_weibull` for `ExponentialPO` and `PO(Rayleigh)` | `RegressionsBentModels.lean` |  |
| Lemma 3 | The shapes of the curves `ψ` and `λ = log ψ'`: (a) and (b) for the odds, (a) to (d) for the hazards. | normal, smallest and largest extreme value under the odds; normal (`κ = 2`), logistic and largest extreme value (`κ = 1`) under the hazards | `odds_shapes`, `haz_shapes` | `RegressionsCurves.lean` |  |
| Lemma 4 | With no way out the rows lose at least a multiple of the sizes of the numbers of the ages and of `γ`. | all four kinds | `bent_lost`; that the count of a range is right `lik_below` | `RegressionsBent.lean` |  |
| Theorem 9 | The odds: with no way out there is a best answer; with `b` known as well, and one age is enough. | all four kinds, an exact failure, two ages in what is left (with `b` known one age, and no exact failure is needed) | `bent_best`, `bent_held_best`; for the models `BentTied.odds_model_best`, `weibullPO_held_best` | `RegressionsBent.lean`, `RegressionsBentModels.lean` |  |
| Theorem 10 | A separation: no best answer, for the odds and the hazards. | all four kinds | `bent_separated`, `BentTied.model_separated` | the same |  |
| Theorem 11 | The hazards: if `κ F(θ) < n_1 min(1, 1 - θ)` for some `θ < 1` the likelihood has no upper limit. | all four kinds | `haz_no_limit`, `haz_model_no_limit`; the example after it `five_ages` | `RegressionsNoLimit.lean`, `RegressionsBentModels.lean` | That a linear programme gives `F` |
| Theorem 12 | The hazards: if there is no way out and `κ F(θ) > n_1 min(1, 1 - θ)` for every `θ < 1` there is a best answer. | all four kinds, an exact failure, two ages in what is left | `haz_best`, `haz_model_best` | `RegressionsHazards.lean`, `RegressionsEnough.lean`, `RegressionsBentModels.lean` |  |
| Theorem 16 | `NormalPO`, and `LogNormalPO` at the exponentials of the ages: two best answers at least, equally good, and a place with the slope 0 that is not one. | the page's twelve failures | `normalPO_two_best`, `lognormalPO_two_best` | `RegressionsTwoBest.lean` | The two numbers -51.283 and -51.256: Lean shows that the one is below the other, at `a = 4`, `b = 0.025`, `γ = 0.34` and not at the page's place |
| Lemma 5 | Numbers that cancel the covariates give a ceiling `B_s(a, b)` without the coefficients, and at the best `γ` for some `(a, b)` its slopes give the likelihood itself. | exact failures, running units, units found failed; with ranges the ceiling of their two parts and what `ω` adds | `ceiling_above`, `ceiling_touches`; `range_ceiling_odds`, `range_ceiling_haz` | `RegressionsCeiling.lean`, `RegressionsCeilingWays.lean` |  |
| After Lemma 5 | A range is, exactly, a running unit, a unit found failed and `ω = log (1 - e^(-d))`: beside them under the odds, inside the second under the hazards. | a range | `range_odds`, `range_haz`; that its two parts are a ceiling for it `range_parts` | `RegressionsCeiling.lean`, `RegressionsCover.lean` |  |
| Theorem 13 | In a parallelogram of `(a, b)`, at every `γ`, the likelihood is at most the page's function of degree two. | rows other than ranges | `cell_square`; one step `cell_ceiling`; where the cell reaches `b = 0` `cell_at_zero`; with the numbers held `cell_held` | the same |  |
| Lemma 7 | The second slope of `g*` is one over `\|g''\|`, which rises, falls, or rises and then falls, so that its most over a cell is at an end; and which numbers are slopes. | both laws, all three functions | `conj_slope_bend`, `bend_haz`, `bend_odds`, `bend_risesThenFalls`, `gbar_of_ends`, `bend_by_slope`; `slopes_haz`, `slopes_odds` | `RegressionsConjugate.lean` |  |
| After Lemma 7 | The most of a function of degree two on the square, by the package's formulas; `ω` is concave and rises, and its bound with `ε`; the second slope of `d`, and how far its brackets move. |  | `square_most`; `omega_concave_rises`, `omega_below`; `range_bend` | `RegressionsCeilingWays.lean` | That the three together are the package's ceiling for a cell with ranges, said in one theorem |
| Theorem 14 | If `B_s` is at most a number on an arc, and `r ∂B_s/∂r ≤ 0` beyond it, the likelihood is at most that number there, at every `γ`. | rows other than ranges, or the two parts of ranges; rows left out by the number 0 `conj_zero` | `wedge_ceiling` | `RegressionsCover.lean` |  |
| After Theorem 14 | The inequality at `r_0` gives it further out, by size and by order. |  | `powers_stay`, `exponentials_stay`, `line_paid`; `by_order`, `line_by_exp` | `RegressionsCeilingWays.lean` |  |
| Theorem 15 | Ceilings that cover `b > 0` say that nothing is better by more than `ε`; and with a strict top in `γ` at `θ̂`, and wedges no higher than it, that there is a highest point. | all four kinds, an exact failure for the second | `cover_within`, `cover_exists` | `RegressionsCover.lean` |  |
| Lemma 6, `F = v ψ'` and `λ'` | `F` rises, `λ'` has the page's sign on each side of 0, `v λ'` falls above 0 under the hazards, and the rests of `F` and the most of `v λ'` are the numbers of the package's table. For every `v`: no computation is left. | normal, logistic and largest extreme value under the hazards; normal, smallest and largest under the odds | `numbers_haz_normal`, `numbers_haz_logistic`, `numbers_haz_max`, `numbers_odds_normal`, `numbers_odds_min`, `numbers_odds_max` | `RegressionsNumbers.lean`, `RegressionsNumbersNormal.lean` |  |
| Lemma 6, the table | In a cell of the table a function is at most the larger of its ends and `M width² / 8`. |  | `table_cell` | `RegressionsCeilingWays.lean` | The bounds `M` of the fourth derivatives; the rounding of the table's own numbers |

### regressions_by_moments

What was tried and found: [`notes/regressions_by_moments.md`](notes/regressions_by_moments.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 | Equation (1) has exactly one solution; it is the lowest point of `Q`, which is strictly convex and rises without limit in every direction. | Any | `moments_one_answer`, `moments_iff_lowest`, `moments_strictly_convex`, `moments_rise` | `RegressionsByMomentsOneAnswer.lean` |  |
| Theorem 2 | Where `s = K λ < 1`, no log of a fitted mean is further from that of the solution than `-log(1 - s)`; as a factor `1 / (1 - s)`; and the distance in the length of `A`. | Any | `moments_off_rows`, `moments_off_factor`, `moments_off_length` | `RegressionsByMomentsHowFar.lean` |  |
| Theorem 3 (a) | A share of at most `min(1, 1/s)` of Newton's step is always taken, so the share is never below `min(1, 1/(2s))`. | Any | `moments_step_taken`, `moments_share_ge` | `RegressionsByMomentsNewton.lean` |  |
| Theorem 3 (b) | From `s ≤ 1/4` all steps are whole, the next `s` is at most `e^s (e^s - 1 - s) ≤ 0.70 s²`, and the five numbers. | Any | `moments_step_whole`, `moments_off_next`, `moments_off_square`, `moments_off_numbers` | `RegressionsByMomentsNewton.lean`, `RegressionsByMomentsArrive.lean` |  |
| Theorem 3 (c) | `s ≤ 1/4` is reached after at most `64 K̄² (Q(start) - Q(best))` steps, and there is such a `K̄`. | Any | `moments_reach`, `moments_steps_bound`, `moments_wide_bounded` | `RegressionsByMomentsArrive.lean` | `K̄` is the least upper bound of `K`; that some place reaches it is not said, and not needed |
| Theorem 3, first sentence | The steps come to the solution from any start. | Any | `moments_newton_arrives` | `RegressionsByMomentsArrive.lean` |  |
| Theorem 4 | The mean of the ratios is 1. If `V > 0`, exactly one shape has the variance `V` in the model, that of the equation of the page. `V = 0`, and there is no shape, exactly if the covariates explain every age. | Any | `moments_ratio_mean`, `moments_model_mean`, `moments_one_shape`, `moments_shape_equation`, `moments_no_variance_iff`, `moments_shape_iff` | `RegressionsByMomentsShape.lean` | The variance of the model is the integral over the density, so the moments of a Weibull are proven too |
| Theorem 4, "five steps give it" | Five steps leave at most `2.3e-17` of the shape's inverse. | Any | `moments_shape_in_five`, from `moments_shape_five_steps` | `RegressionsByMomentsFilled.lean`, `RegressionsByMomentsShape.lean` |  |
| Theorem 5 | The product of the spacings of the ages brought to the covariates 0 has exactly one best Weibull exactly if the covariates do not explain every age, and every other top is ruled out. | Weights of 1 or more | `moments_spacings_iff`, `moments_spacings_one_peak` | `RegressionsByMomentsSpacings.lean` |  |
| Theorem 5, if they do | There is no best one with more than one unit; with one unit the best ones are those with the median at its age, one scale at each shape, and (R) allows no covariate. | The same | `moments_spacings_none`, `moments_spacings_line` | `RegressionsByMomentsSpacings.lean` |  |
| Theorem 5, Newton's steps | The steps of the page on moments and spacings, halved where they overshoot, reach the best one from any start; from some step on they are whole and square the distance, but for a factor. | The same | `moments_spacings_steps` | `RegressionsByMomentsClimb.lean` | By `halved_newton_arrives` and `rows_hill` of `direct_moments_and_spacings.rst`, which take weights that are not whole. The place is `(beta log alpha, beta)`. That the measure is the likelihood of made-up rows (Theorem 6 of `other_measures.rst`, here for failures alone) is `moments_spacings_rows` |
| Theorem 6 | With one covariate the product of the spacings of all units in one line is 0 at every slope at which two units meet, whatever `mu` and `b`; it has a peak between each two neighbouring ones; so with `m` of them there are at least `m - 1` peaks. | 2 units or more, no two of which agree in both the covariate and the age; the covariate does not explain every age | `moments_line_bottom`, `moments_line_peak`, `moments_line_many` | `RegressionsByMomentsPeaks.lean` |  |
| Theorem 7 | `(alpha, beta, beta c)` of `WeibullPH` is the same law at every `z` as `(alpha, beta, c)` of `WeibullAFT`, the map is one to one, and one is the answer exactly if the other is, by moments and by spacings. | Any; by spacings weights as above | `moments_ph_same_law`, `moments_ph_one_to_one`, `moments_ph_by_moments`, `moments_ph_by_spacings`, with `moments_answer_by_law`, `moments_spacings_by_law` | `RegressionsByMomentsModels.lean` |  |
| Theorem 8 (a) | With all ages times `k` the scale is times `k`, and the shape and the coefficients stay. | Any | `moments_time_unit`, `moments_time_unit_spacings` | `RegressionsByMomentsModels.lean` |  |
| Theorem 8 (b) | With the covariates `B z + h` the coefficients are `B⁻ᵀ c`, the shape stays, and the scale is `alpha e^(B⁻ᵀ c · h)`. | Any | `moments_covariate_units`, `moments_covariate_units_spacings` | `RegressionsByMomentsModels.lean` |  |

### regressions_by_moments_two_laws

What was tried and found: [`notes/regressions_by_moments_two_laws.md`](notes/regressions_by_moments_two_laws.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| "From the logs" | Least squares on the logs has exactly one answer. | Any | `two_laws_one_least` | `TwoLawsLeast.lean` |  |
| "By moments", the LogNormal | If the covariates do not explain every age, exactly one LogNormal regression is most likely: that with the coefficients of least squares on the logs and with the mean of the squares for `σ²`. | Any | `two_laws_lognormal_moments_likely`, `two_laws_lognormal_moments_one` | `TwoLawsNormalFit.lean` |  |
| The same, in brackets | The spread `√(log(1 + V))` from the mean and the variance of the ages is below `√(log N)`. | Weights of 1 or more, `N ≥ 2` in all | `two_laws_lognormal_spread_bound` | `TwoLawsNormalFit.lean` |  |
| Theorem 1 | If the covariates do not explain every age, exactly one LogLogistic regression has the coefficients of the means, the mean `e^θ0` at `z = 0` and the relative variance `V` (and then at every `z` the mean `e^(θ0 + γ z)` and the same `V`): `tan w / w = 1 + V`, `beta = π / w`, `alpha = e^θ0 sin w / w`. | Any | `two_laws_one_regression`, `two_laws_moments_iff`, `two_laws_one_moments`, `two_laws_moments_scale` | `TwoLawsShape.lean` |  |
| Theorem 1, the steps | Four steps bring `w²` within `1.7e-18` of itself. | Any | `two_laws_four_steps` | `TwoLawsShape.lean` |  |
| Theorem 2 | `V < N - 1` and `beta > 2 + 8 / (π² N)`. | Weights of 1 or more, `N ≥ 2` in all | `two_laws_variance_bound`, `two_laws_shape_bound` | `TwoLawsShape.lean` |  |
| Theorem 3 | For a LogNormal and a LogLogistic, the coefficients from the means or from the logs: exactly one best law by spacings if the covariates do not explain every age, and Newton's steps reach it from any start. | Weights of 1 or more | `two_laws_spacings_one` | `TwoLawsSpacings.lean` |  |
| Theorem 3, if they do | All brought ages are the same, and there is no best law. | The same, two units or more | `two_laws_spacings_none` | `TwoLawsSpacings.lean` |  |
| Theorem 3, other units | With all ages times `k` the coefficients and the spread stay and the scale is times `k`; with the covariates `B z + h` the law at each unit is the same. Coefficients from the means stay from the means, and from the logs from the logs. | The same | `two_laws_spacings_time`, `two_laws_spacings_covariates` | `TwoLawsSpacings.lean` |  |
| Theorem 4 (a) | If `T` has the mean `e^θ0`, then with probability 1 there is exactly one answer from the means from some `N` on, and it goes to `(θ0, γ)`. | A random sample | `two_laws_means_arrive` | `TwoLawsMeans.lean` |  |
| Theorem 4 (b) | If `T` is LogLogistic with a shape above 1 and at most 2, then with probability 1 `V` grows without limit and the shape by moments goes to 2. | A random sample | `two_laws_shape_to_two` | `TwoLawsInfinite.lean` |  |
| Theorem 5, the table | `√N` times the error of `γ` goes in law to a normal one with the mean 0 and the variance matrix `κ C⁻¹`, `κ` as in the table, for each of its six cells. | A random sample; from the means a LogLogistic has a shape above 2 | `two_laws_lognormal_means`, `two_laws_lognormal_logs`, `two_laws_lognormal_likely`, `two_laws_loglogistic_means`, `two_laws_loglogistic_logs`, `two_laws_loglogistic_likely` | `TwoLawsTable.lean` | For any law of `T` with the variance that is needed: `two_laws_means_normal` (`MeansNormal`), `two_laws_logs_normal` (`LogsNormal`) |
| Theorem 5, last sentence | The `κ` of the logs is below that of the means at every `σ` and at every shape above 2. |  | `two_laws_logs_below_lognormal`, `two_laws_logs_below_loglogistic` | `TwoLawsKappa.lean` |  |

### repair

What was tried and found: [`notes/repair.md`](notes/repair.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The age at the start of a row is a polynomial in q, with no constant, no coefficient below 0 and a last one above 0; it rises, and its first two slopes are not below 0. | any item | `repair_age_kijimaI`, `repair_age_kijimaII`, `repair_age_ara`, `repair_age_first`, `AgeAt.strictMonoOn`, `AgeAt.repair_age_slopes` | RepairAges |  |
| Lemma 2 | At the best scale a group adds `P_i`, with no failure at most 0; the likelihood and `P` have the same peaks. | rows in groups | `group_le_zero`, `group_le_term`, `group_eq_term`, `scaled_le_profile`, `scaled_best`, `same_peaks`, `same_peaks_plain` | RepairProfile, RepairPeaks |  |
| Lemma 3 | `P` is strictly concave in the shape, with the slope `sum log u - N E[log t]`. | groups, each with a failure and a gap above 0 | `profile_slope`, `profile_strictConcave` | RepairProfile |  |
| Theorem 1 | G1 has a highest point exactly when no direction of the page's kind is there; it is then the only one, with no other peak and no other flat point. | Weibull, LogNormal, LogLogistic; Exponential and Rayleigh with a known shape; any covariates | `repair_g1_best`, `repair_g1_unique`, `repair_g1_no_other_peak`, `repair_g1_no_other_flat`, `repair_g1_lives`; with a known shape `repair_g1_held`, `repair_g1_held_no_other_peak`, `repair_g1_held_no_other_flat` | RepairG1 (with RepairLine), RepairG1Climb |  |
| Convergence (G1) | A climb of the kind of the first page's Theorem 4 converges to the best answer from every start. | as Theorem 1 | `repair_g1_climb`, `repair_g1_held_climb`, `repair_g1_smooth` | RepairG1Climb |  |
| Theorem 2 | Tangents at several points, with weights whose slopes add up to 0, give a ceiling. | as Theorem 1 | `repair_g1_ceiling`, `repair_g1_held_ceiling` | RepairG1, RepairG1Climb |  |
| Other lives (G1) | No best answer where the trend runs off, and no ceiling where some q stretches one life to every failure's gap and to none longer. | the first for a life that is passed with a chance above 0 at every age, the second for one that gathers; no covariates | `g1_trend_no_only`, `g1_trend_none`, `g1_no_ceiling_lives` | RepairG1Lives | The first for a life that ends, as a Uniform |
| Theorem 3 | ARA has a highest point exactly under the conditions of the page. | any memory, any covariates, ties; Weibull, Rayleigh | `repair_ara_weibull`, `repair_ara_rayleigh` | RepairNone (with RepairBest, RepairAra) |  |
| Lemma 4 | The edge has a highest point, is approached, and is the upper limit for old items; the closed form of `B` for Kijima I. | no tie, some item failed twice | `edge_has_best`, `edge_bounded`, `logLik_tendsto_edge`, `old_upper_limit`, `edge_height_kijimaI` | RepairKijima, RepairKijimaBest, RepairRayleighTies |  |
| Theorem 4 | Kijima I and II have a highest point exactly under the four conditions. | some item failed twice, any covariates | `repair_kijima_weibull` | RepairKijimaBest |  |
| Corollary | From the data alone: with 1 to 3 there is a highest point if `c* = 0` or `c* Δ > 0`. | some item failed twice, any covariates | `slope_from_edge`, `repair_best_of_shift` | RepairShift |  |
| Theorem 5 | The same where no item failed twice; the best repair is then perfect. | an item was watched after its failure | `repair_once_weibull`, `once_perfect`, `once_none` | RepairOnce |  |
| The Rayleigh life (Kijima) | A highest point exactly when the covariates do not separate; with ties, by the mean of `d` over the failures against `D`. | no tie, any covariates; ties, no covariates | `kijima_best_iff_rayleigh`; `ray_far`, `rayleigh_ties_best`, `rayleigh_ties_none`, `rayleigh_ties_equal` | RepairKijimaBest, RepairRayleighTies |  |
| Theorem 18 | An Exponential life: no dependence on q, a highest value exactly when the covariates do not separate, and its size. | any repair, ties | `logLik_exponential`, `repair_exponential`, `exponential_every_repair`, `exponential_height` | RepairNone |  |
| Other lives (they gather) | Each life of the page has members with a density at any time as high as asked for and a chance of passing it that stays above 0. | Normal, LogNormal, Logistic, LogLogistic, GumbelLEV, Weibull, Gamma, Gompertz, BirnbaumSaunders, InverseGaussian, ExpoWeibull, GeneralizedGamma, GeneralizedF | `gathers_normal`, `gathers_logNormal`, `gathers_logistic`, `gathers_logLogistic`, `gathers_gumbelLEV`, `gathers_weibull`; `gathers_gompertz`, `gathers_birnbaumSaunders`, `gathers_inverseGaussian`, `gathers_gamma`, `gathers_expoWeibull`, `gathers_generalizedGamma`, `gathers_generalizedF` | RepairLives, RepairGathers | The third thing that the page asks of a life that gathers, a chance of passing any earlier time that tends to 1. No proof uses it |
| Theorem 16 | If one age explains the data at some repair, the likelihood of a life that gathers has no upper limit. | ARA, Kijima I and II, no covariates, no tie | `repair_one_age_lives` | RepairLives |  |
| Theorem 17 (a) | A very old item: no upper limit where the first gaps that ended in a failure are the same and none is longer; so never a best answer for one item under Kijima I. | Kijima I and II, LogNormal, LogLogistic; ties too | `repair_old_logNormal`, `repair_old_logLogistic`, `repair_old_one_item` | RepairOldItems (with RepairOld) |  |
| Theorem 17 (b) | Where no item failed twice every parameter values have better ones. | the same lives; an item was watched after its failure | `repair_old_none` | RepairOldItems (with RepairOld) |  |
| Theorem 6 | Two peaks where the slope at the shape 1 has opposite signs at the perfect and the minimal repair; the data of the page have them. | ARA with any memory; Kijima I and II, some item failed twice or none; no covariates, no tie | `slope_at_one`, `best_shape_one`, `repair_two_peaks_ara`, `repair_two_peaks_kijima`, `repair_two_peaks_once`, `repair_two_peaks_data` | RepairTwoPeaks, RepairPeaksItems | The table of published data, whose numbers are a program's, and the formula for the slope at `q = 0` above it |
| Theorem 7 | One peak, and no other flat point, with a Rayleigh life. | Kijima I, ARA with memory 1; no covariates; ties too | `rayleigh_slope_once`, `zero_slope_rayleigh`, `repair_one_peak` | RepairPeaks |  |
| Theorem 20 | The best shape is 1 at no more than `2 k + 1` repairs above 0. | Kijima I, ARA with memory 1; no covariates, no tie | `repair_valleys` | RepairValleys |  |
| Lemma 5 | The slope of the best over the shapes. | groups, no tie | `repair_envelope`; at a held shape `profile_slope_repair`, with ties too | RepairEnvelope, RepairCells | A Weibull life with a tied failure, which has no maximum |
| Lemma 6 | What moves which way in a row. | one row | `repair_mean_falls_age`, `repair_mean_falls_shape`, `repair_chance_falls`, `repair_ratio_rises_age`, `repair_ratio_falls_shape`, `repair_mass_falls_shape`, `repair_mass_rises_age`, `repair_mass_falls_age`, `repair_ages_rise` | RepairMeans |  |
| Theorem 8 (1) | Bounds on the slopes in a cell, from the values at its ends; the cell from `q = 0` too. | groups; the means over the rows ask for every gap above 0 | `mean_le_of_bounds`, `mean_ge_of_bounds`, `cell_weight`, `cell_log`, `cell_growth`, `cell_growth_ratio`, `first_cell_low`, `first_cell_high`, `cell_failure`, `meanLog_eq`, `meanGrowth_eq` | RepairCells, RepairFirstCell, RepairCellsTies | That the two means are means of the rows' own, where a failure is tied (its row has the weight 0) |
| Theorem 8 (2) | The best shape is between two at which the slope has opposite signs. | groups | `cell_shape` | RepairCells |  |
| Theorem 8 (3) | A cell in which `p` rises, falls, or has a ceiling. | groups; ties too | `cell_rises`, `cell_falls`, `cell_ceiling`; `cell_rises_ties`, `cell_falls_ties`, `cell_ceiling_ties` | RepairCells, RepairCellsTies |  |
| Theorem 8 (4) | All cells together. | any function | `cells_ceiling` | RepairCells |  |
| Theorem 9 | The ceiling of the tail. | groups, no tie | `repair_tail_ceiling`, `lam_first`, `lam_later` | RepairTail |  |
| Theorem 10 | Which way the tail goes, and to what. | groups, no tie | `repair_tail_way`, `edge_height` | RepairWay, RepairHand | A Weibull life with a tied failure, which has no maximum |
| Theorem 15 | The tail of a Rayleigh life falls. | groups, ties too | `repair_tail_rayleigh` | RepairTail |  |
| Theorem 11 | Cells and tail together: a ceiling, no maximum, or a maximum. | groups; ties too | (1) `repair_two_together`, `tail_of_falls`, `tail_of_rises`, `repair_two_together_ties`; (2) `repair_rises_none`, `repair_rises_none_ties`; (3) `repair_falls_best`, `repair_falls_best_rayleigh` | RepairHand, RepairFirstCell |  |
| Theorem 14 | Rounding. |  |  |  | All of it: it is about the program, in the arithmetic that the page supposes |
| The height of the edges | The number that the code takes for the height of an edge is no less than it. | groups | `edge_ceiling`, `shape_ceiling` | RepairFar |  |
| Theorem 12 | ARI has a highest point exactly under the two conditions; it can have two peaks. | a power law and CoxLewis, any memory, any covariates; a constant rate (`repair_ari_constant`) for rows, the others for items | `repair_ari`, `repair_ari_plain`, `repair_ari_constant`; `repair_ari_two_peaks` | RepairAriItems (with RepairAri, RepairAriBest), RepairAriPeaks | A failure at age 0 under CoxLewis |
| Theorem 13 | A search in boxes, and the bounds outside the box. | ARI; Kijima I and II and ARA; covariates, groups | `repair_boxes`, `repair_boxes_ari`, `repair_boxes_age`; outside: `outside_large_power`, `outside_large_cox`, `outside_small_power`, `outside_small_cox`, `outside_coefficient`, `outside_coefficient_below`, `outside_large_shape`, `outside_small_shape` | RepairHand, RepairBoxes, RepairOutside, RepairFar | That the ranges of the search hold every value: Theorem 5 (a) of the page on the general prover |
| Theorem 19 | The number of strict peaks is at most one that depends only on how many rows there are. | Kijima I and II, ARA with any memory; Weibull, no covariates, no tie | `repair_peaks_bounded`; its steps `agesChain_chain`, `slopes_flat`, `polyIn_tops`, `peaks_to_solutions`, `peaks_in_the_plane` | RepairManyPeaks, RepairPfaffAges, RepairPfaff, RepairSard | Khovanskii's theorem, which the page quotes: it is not proven, but a hypothesis with a name (`Khovanskii`, RepairPfaff), for two equations in the plane and without its number. No code uses Theorem 19 |

### rows

What was tried and found: [`notes/rows.md`](notes/rows.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | Only the order of the ages counts for what is taken and which terms it has | any row, any form | `rows_order_only` | RowsTerms | nothing |
| Theorem 1, which rows are taken | A row is taken exactly if its flag goes with its ages, it is legal, and it is not running at its own entry age | any row, any form | `row_taken_iff` | RowsTerms | missing values (NaN), which are no ages; blanks in `c`, `n` or `w`, and counts or weights that are refused |
| Theorem 1, the terms | The terms add the log of the chance of what is known, given its window | any row taken, any law on the ages with `∞` | `row_value` | RowsTerms | nothing |
| Lemma 2 | Many rows are taken row by row, and refused if one is | any rows | `rows_taken`; the rows put together: `rows_same_units` | RowsChanges | the steps of the grouping itself; that a row typed with both an age and a range is left out first, with a warning |
| Theorem 2 (a) | Another order, rows put together or taken apart: the same likelihood | any rows, counts and weights | `rows_same_units`, `rows_any_order`, `rows_put_together`, `rows_taken_apart` | RowsChanges | nothing |
| Theorem 2 (b) | A life cut into stays: what the two rows add is what the one added (`rows_stays`); the likelihood is the same without weights, and over the scale `k` with them (`rows_stays_data`) | failed at a known age or running | `rows_stays`, `rows_stays_data` | RowsChanges | nothing |
| Theorem 2 (c) | Joined data | any rows | `rows_joined`, `rows_joined_weights` | RowsChanges | nothing |
| Theorem 2 (d) | Digits saved | - | none | - | all of it: it is about a file |
| Theorem 2 (e) | Another clock | any rows; the density above 0 at the failures | `rows_clock`, `divide_clock`, `rows_rescaled`, `rows_rescaled_regions` | RowsChanges | that a named family is closed under a change of units is asked for |
| Theorem 3 (a) | `to_xrd` gives the units at risk from after the entry up to and with the last age | failed at a known age or running, entered late or not | `risk_to_xrd`, `risk_step` | RowsAtRisk | nothing |
| Theorem 3 (b) | `from_xrd` refuses exactly if more came than were running, and else gives `d` and `q - e` | the same | `risk_refused_iff`, `risk_given_back` | RowsAtRisk | nothing |
| Theorem 3 (c) | The counts come back exactly if all entered before the first age, the rows if none entered late | the same | `risk_counts_back_iff`, `risk_rows_back_iff` | RowsAtRisk | nothing |
| Theorem 3 (d) | The rows given have the same numbers at risk and failed | the same | `risk_same_table`, `risk_ages_gone` | RowsAtRisk | the estimates are not named: they are functions of these numbers |
| Theorem 4 | A row says nothing exactly if what is known and the window are the same above `x₀` | any legal row but a failure at a known age | `silent_iff`; its term is 0: `silent_adds_zero`, `silent_row_adds_zero`; the remark and the table: `silent_no_window`, `silent_table`, `silent_not_normal` | RowsSilent | nothing |
| Theorem 5 | A result never changes with such rows exactly if it is that of the others | any rows, any result | `silent_result_iff` | RowsSilent | nothing |
| Theorem 5 (a) | The likelihood | any rows and weights | `silent_likelihood`, `silent_likelihood_weights` | RowsSilent | the computer's derivative of a term that is 0 |
| Theorem 5 (b) | The numbers at risk | running at `x₀` or before, every failure above | `silent_risk` | RowsSilent | the estimates are not named, as above |
| Theorem 5 (c) | Turnbull's masses at rest; Kaplan-Meier's, Nelson-Aalen's and Fleming-Harrington's numbers made of them | any rows and windows with a chance | `turnbull_silent_share`, `turnbull_silent_rest`, `turnbull_silent_counts`, `turnbull_silent_km_na`, `turnbull_silent_fh`, `turnbull_silent_fh_km`, `turnbull_silent_fh_var` | RowsSilentTurnbull | the piece cut in two by a new age; that the steps come to rest |
| Theorem 5 (d) | `i = (N + 1) G`, and the positions are free of `N` exactly for `A = 0`, `B = 1` | any units at risk | `silent_rank`, `silent_positions_iff` | RowsSilent | nothing |
| Theorem 5 (e) | The mean log spacing is another multiple of itself | units running at 0 | `silent_spacings` | RowsSilent | nothing |
| Theorem 5 (f) to (i) | What the program does with such rows | - | none | - | all of it: no theorem, but what was read |
| Theorem 6 | In a regression each row has its own covariates | any rows, any law for each covariate | `rows_regression` | RowsChanges | nothing |

### solved_gompertz

What was tried and found: [`notes/solved_gompertz.md`](notes/solved_gompertz.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 (a) | At every shape the log-likelihood is strictly concave in the rate, so one rate at most is best. | Rows of every kind in every window, with (D), any weights; any shape | `gomp_strict`; with the rate 0 `gomp_bends_down` | `SolvedGompertzCurve.lean` |  |
| Lemma 1 (b) | On a closed stretch of shapes, 0 in it or not, the highest value at each shape stays within `C h ^ 2 / 2` of its tangent, and so each piece has a ceiling that is too high by `C h ^ 2` at most. | the same | `gomp_near_tangent`, `gomp_ceiling`; the best rates: `gomp_rate_between` | the same |  |
| Lemma 1 (c) | With an exact failure in a window without an end, Lemma 1 (b) holds with the page's `h₀` and `C`, on the whole line. | the same, all finite ends within 1/2 of one age (`GScaled`) | `gomp_numbers_near_tangent` | `SolvedGompertzNumbers.lean` |  |
| Lemma 1 (d), Lemma 3 of the first page | The value at a rate of 0 is a limit of the likelihood, so not above the best limit; with a slope of at most `g` there the highest value is above it by at most `g ^ 2 / (2 μ)`. | every failure in a window that ends | `gomp_limit_at_zero`, `gomp_limit_not_above`, `gomp_rate_zero_ceiling`, `gomp_slope_at_zero`; that `B^∞` of the page on windows (`limitOf`) is not below it: `limit_facts` | `SolvedGompertzRate.lean`, `SolvedGompertzWindows.lean` |  |
| Lemma 1 (d), Lemma 4 of the first page | Each row known to have failed adds at least the page's number to minus the second slope in the rate; a slope of `g` adds at most what the page says; and a sum of steps. | Any legal rows, any weights | `gomp_row_bend_least`, `gomp_better_rate_adds`, `gomp_steps_gain`; together `GAdds`, `gomp_adds_above` | the same |  |
| "What the pieces of the package ask for" | The mean rises with the shape on the whole line, the variance falls with its size; turned round, a shape is its negative. | any stretch of ages | `ageTilt_mono`, `ageSpread_anti`, `ageTilt_turn`, `ageSpread_turn` | `GompertzStrip.lean` |  |
| The same, the ceilings of the pieces | The ceilings that the package works out for a piece are above the curve and serve Theorem 1. | As Lemma 1 (b) | `gPieceCeiling_above`, `gPieceCeiling_serves`; with `B^∞` and nothing assumed `package_serves` | `SolvedGompertzPieces.lean`, `SolvedGompertzWindows.lean` | the rounding, and which line and which steps the program takes: `gPieceCeiling` is the least number over all lines and over all ways of Lemma 4 (the curvature, the way down to the rate 0, any steps to larger rates) |
| "The two ends", large `b` | From a shape `B > 0` on a ceiling holds that tends to no more than the curve's own upper limit. | As Lemma 1 (b) | `gHighest_rising` (it is a Weibull on the ages `e ^ y`), then `upper_above`, `upper_tends`; put together in `gomp_ceilings` | `SolvedGompertzRight.lean`, `SolvedManyPeaksFar.lean` | the page says "no more than `T`"; here it is the curve's own upper limit, which is all that Theorem 1 needs |
| Lemma 2 | For every age `c` and every `B > 0` with `B d ≥ 1`, `E₂(B)` is above the curve at all shapes up to `-B`; and with the last start of the units found failed for `c` (any age if there are none) it tends to `R`, or to minus infinity where `R` is ruled out. | Rows of every kind in every window | `down_above`, `shown_above`; `down_tends` (with `LastEntry`), of its two halves `down_at_least` for every `B` | `SolvedGompertzDown.lean` |  |
| Theorem 1 | The method stops for every `ε > 0`, and then `L - ε ≤ H ≤ L`, and no Gompertz is above `H + ε`. | As Lemma 1 (b). Beyond the lower end the least of the ceilings of Lemma 2 over a few ages, the page's `c` among them. On the pieces any ceilings that do what the page says (`GPieceCeiling`), which those of Lemma 1 and those of the package do. `B^∞` is that of the page on windows (Theorem 16 (a) there, `gompTop`) | `gomp_solved`; its parts `gomp_right`, `gomp_ends` for any number `R ≤ best ≤ L` and any `EndCeiling` (`few_serve`, `least_serves`); `gomp_bounded`, `gomp_second_order_serves`, `limit_facts`; for any curve on the line `line_method_right`, `line_method_ends` | `SolvedGompertzWindows.lean`, `SolvedGompertzRight.lean`, `SolvedGompertzMethod.lean` |  |
| Theorem 2, the looks | Theorem 2 (a) and (b) of the first page. | As Lemma 1 (b), any stretch of the line with a best shape inside | `gomp_looks`, `gomp_looks_peaks`; with an `h₀`, `halved_looks`, `halved_looks_peaks` for any curve | `SolvedGompertzLooks.lean`, `SolvedManyPeaksLooks.lean` |  |
| Theorem 2, where the best shape is | Theorem 3 (a) of the first page. | the same | `line_best_shape_left`, `gomp_left_near_best` | `SolvedGompertzLooks.lean` | with the package's own ceilings it needs `L > B^∞`, as on the first page |
| Theorem 2, the stretches about the best shapes | Theorem 3 (b) and (c) of the first page. | the same, a best rate above 0 and a second slope below 0 at each best shape | `gomp_tops` (with `GAlone`), `gomp_newton`; `off_by_slope`, `newton_arrives`, `same_height` for any curve | `SolvedGompertzTops.lean`, `SolvedManyPeaksNewton.lean` |  |
| Theorem 18 (a) to (c) of the counting page, "for every `b`" (in the proof of Theorem 2) | The rate is near, the two ranges hold the slopes, and a strip of the third kind has one peak or none, by the signs at its ends. | Rows of every kind, (D), any stretch of the line | `g_rate_near`, `g_slope_in_range`, `g_bend_in_range`, `g_third_is_curved`, `g_peaks_on_strip`; `g_ranges_shrink`, `g_second_near`, `g_third_near` | `SolvedGompertzKinds.lean`, `SolvedGompertzStrips.lean`, `SolvedGompertzRanges.lean` | the count over a whole row of strips: the page claims none |
| "Whether there is a best answer", `R = 0` | Every Gompertz has a log-likelihood below 0, `L = 0`, and none is best. | Rows of every kind in every window, with (D) | `gomp_none_if_entry` | `SolvedGompertzNone.lean` | the other sentences of that part are Theorem 16 of the page on windows |

### solved_many_peaks

What was tried and found: [`notes/solved_many_peaks.md`](notes/solved_many_peaks.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| (D) | Where there is a best answer (D) holds, so it asks for nothing of such a likelihood. | Rows of every kind in every window that say something; a Weibull, a Gumbel, a GumbelLEV | `weibull_best_apart`, `best_apart`, `explained_or_apart` | `SolvedManyPeaksExplained.lean` |  |
| Lemma 1 | On a closed stretch of shapes the highest value at each shape stays within `C h ^ 2 / 2` of its tangent, and so each piece has a ceiling that is too high by `C h ^ 2` at most. | Rows of every kind in every window, with (D), any weights | `highest_near_tangent`, `ceiling_second_order`, `rate_between`; for the Gumbel and the GumbelLEV `line_near_tangent` | `SolvedManyPeaksCeiling.lean`, on `SolvedManyPeaksBend.lean`, `SolvedManyPeaksRows.lean`, `SolvedManyPeaksBest.lean`; `SolvedManyPeaksGumbel.lean` |  |
| Lemma 2 | With an exact failure in a window without an end, Lemma 1 holds with the page's `h₀` and `C`. | As Lemma 1, the logs of the finite ages at most 1/2 in size (`Scaled`) | `numbers_near_tangent`; `ceiling_at` makes the ceiling of it | `SolvedManyPeaksNumbers.lean` |  |
| Lemma 3 (a) | The value at a rate of 0 is a limit of the likelihood, and so not above the best limit. | As Lemma 1 without (D), `N_O = 0`; the best limit with (D) | `limit_at_zero`, `limit_formula`, `limit_not_above`; that `B^∞` of the page on windows (`weibLimit`) is above it: `weib_limit_facts` | `SolvedManyPeaksZero.lean`, `SolvedManyPeaksWindows.lean` |  |
| Lemma 3 (b) | With the slope there at most `g`, the highest value is above it by at most `g ^ 2 / (2 μ)`, and not at all if `g ≤ 0`. | the same | `rate_zero_ceiling`; the slope: `slope_at_zero` | the same |  |
| Lemma 4 (a) | Each row known to have failed adds at least the page's number to minus the second slope in the rate, and none less than 0; their sum serves as `μ`. | Any legal rows, any weights | `row_bend_eq`, `row_bend_least`, `better_rate_adds` | `SolvedManyPeaksRate.lean` |  |
| Lemma 4 (b) | With the slopes at some rates known, no rate adds more than a sum of steps. | the same | `steps_gain` (any concave function), `rows_steps_gain`; both ways of Lemma 4 together: `Adds`, `adds_above` | the same |  |
| "The ceilings of the package" (after Lemma 4) | The ceilings that the package works out for a piece are above the curve, and tend to no more than Theorem 1 allows. | As Lemma 1 | `pieceCeiling_above`, `pieceCeiling_serves`; with `B^∞` of the page on windows and nothing assumed `weib_package_serves` | `SolvedManyPeaksPieces.lean`, `SolvedManyPeaksWindows.lean` | the rounding, and which line and which steps the program takes: see "The ceilings" below |
| Lemma 5 | There is a number not below the curve on all shapes up to a lower end, and one on all from an upper end on, and in the limit they are not above the curve's own upper limits there. | As Lemma 1 | `lower_above`, `lower_tends`, `upper_above`, `upper_tends` | `SolvedManyPeaksStart.lean`, `SolvedManyPeaksFar.lean` | see "The ceilings" below |
| Theorem 1 | The method stops for every `ε > 0`, and `H` is then within `ε` of the least upper bound and not above it; so it does wherever there is a best answer. | Any curve, with what its ceilings have to do as a hypothesis (`Ceilings`); then the rows of Lemma 1, for any ceilings of the pieces with the page's property (`PieceCeiling`), which those of Lemma 1 and those of the package have. `B^∞` is the best limit of the page on windows (Theorem 2 there, `limitTop`) | `weibull_solved`; its parts `weibull_ends`, `weibull_right` for any number between the limits at a rate of 0 and `L`; `weibull_bounded`, `second_order_serves`, `weib_limit_facts`; `weibull_best_found`; for any curve `method_ends`, `method_right`, `curve_bounded`; `line_right_and_ends` for the Gumbel and the GumbelLEV (its `E₀`, `E₁` are those of `line_ceilings`: Lemma 5's with the constant added) | `SolvedManyPeaksWindows.lean`, `SolvedManyPeaksRight.lean`, `SolvedManyPeaksMethod.lean`, `SolvedManyPeaksExplained.lean`, `SolvedManyPeaksGumbel.lean` |  |
| Theorem 2 (a) | How many looks it takes at most. | As Lemma 1 | `halved_looks` (any curve), `weibull_looks` | `SolvedManyPeaksLooks.lean`, `SolvedManyPeaksWeibull.lean` |  |
| Theorem 2 (b) | With a bend at each top they grow with the log of `1 / ε`. | As Lemma 1 | `halved_looks_peaks` (any curve), `weibull_looks_peaks` | the same |  |
| Theorem 2 (c) | No number of looks holds for all data. | Units looked at once, some of them in windows with two ends, whole counts | `no_number_of_looks`, on `level_tops`, `one_top`, `looks_at_least` | `SolvedManyPeaksLevel.lean`, `SolvedManyPeaksMany.lean` |  |
| Theorem 3 (a) | What is left closes in on the best shapes; if `L` is above the limits at both ends, the ends come to stand where their ceilings are below `H`. | As Lemma 1 | `best_shape_left`, `left_near_best`, `left_near_one_best`, `weibull_left_near_best`; `ends_there` and, all put together, `left_closes_in` | `SolvedManyPeaksLooks.lean`, `SolvedManyPeaksWeibull.lean`, `SolvedManyPeaksMoved.lean` | with ceilings other than those of Lemma 1, see below |
| Theorem 3 (b) | Where the best shapes stand alone, the pieces left lie in short stretches about them with one peak each; the slope says how far off a shape is and how much lower; Newton's steps that are kept in arrive. | As Lemma 1, a best rate above 0 and a second slope below 0 at each best shape | `weibull_tops` (with `Alone`), `off_by_slope`, `weibull_newton`, `newton_arrives` | `SolvedManyPeaksTops.lean`, `SolvedManyPeaksNewton.lean` |  |
| Theorem 3 (c) | The ranges of two peaks of one height always have a point in common. | any | `same_height` | `SolvedManyPeaksNewton.lean` |  |
| Theorem 4 (a) | All that is known of a dropped piece is that every value on it is below `H`. | As Lemma 1 | `dropped_below`; that it can hold any number of peaks: `many_peaks` (`ManyPeaks.lean`) | `SolvedManyPeaksAll.lean` |  |
| Theorem 4 (b) | With ends, and where (2) and (3) hold, every cut into short enough pieces settles each piece, and the falling pieces of the third kind are as many as the peaks. The first kind is shown by one of the two tests of the counting page's Theorem 18 (d) (`Tested`). | As Lemma 1, with the hypotheses of the counting page's Theorems 16 and 17 | `all_peaks`, on `settled_in_the_end`, `settled_near`, `ranges_shrink`, `second_near`, `third_near`, `first_near`, `tested_first` | `SolvedManyPeaksAll.lean`, `SolvedManyPeaksSettled.lean`, `SolvedManyPeaksRanges.lean` | the second and the third kind are shown for ranges near enough to the true ones, and the tests of the first for the true slopes; that outward rounding is near enough is not said |
| Theorem 4 (c) | Where (2) or (3) fails no stretch about the shape is ever settled; and it does not begin for the data named. | As Lemma 1 | `never_settled`, `never_settled_at_zero`, `no_end_if_explained`, `small_end_iff` (`SmallShapes.lean`) | the same |  |

### truncated

What was tried and found: [`notes/truncated.md`](notes/truncated.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | A range, or a failure at a known age, has little of its window where the density falls fast before it. | any density | `range_far_out`, `known_far_out` | `TruncatedLemmas.lean` |  |
| Lemma 2 | A density that is not much higher at an age than on a stretch is bounded by the chance of the window over the length of the stretch. | any density | `beside_a_stretch` | `TruncatedLemmas.lean` |  |
| Lemma 3 | After the mode the density over the chance of the window is at most `K max(a, 1 / (y - l))`. | the four laws | `known_after_mode` | `TruncatedLemmas.lean` |  |
| Falling exponentially | `X_+` and its mirror image are concave in the rate `H`, as the variance of `exp(-Hy)` cut to a stretch grows with its length. | all rows | `limits_concave`, `bend_falls` | `TruncatedFallConcave.lean` |  |
| Theorem 1 | Along members that leave every closed and bounded set the log-likelihood ends no higher than the highest of the four limits, and along some it tends to that. | all rows, `s* > e*`, or `s* = e*` without a failure at a known age; for a GumbelLEV none at the end of its own window | `ways_out` | `TruncatedLimitsReached.lean` |  |
| Theorem 2 | There is a highest point exactly if some member is as high as the highest limit, and always if all four are ruled out. | as Theorem 1 | `best_iff_limits`, `best_of_no_limit` | `TruncatedLimitsReached.lean` |  |
| Theorem 3 | Where one time explains every row there is no highest point; the log-likelihood has no upper limit with a failure at a known age, and else comes near 0 and never gets there. | all rows | `families_no_best_of_one_time`, `no_upper_limit`, `near_zero_never_there` | `TruncatedOneTime.lean` |  |
| Theorem 4 | Where ranges touch at one time from both sides, no member is above `T`, and there is no highest point unless every row fills one of the two sides of one window; then a curve of members is best. | all rows without a failure at a known age | `families_touch`, `touch_best_iff`, `touch_curve` | `TruncatedTouch.lean` |  |
| Theorem 4a | Without a window or a row that has two finite ends, and with the units without a window all failed or all running, there is no highest point. | all rows | `no_best_of_flat` | `TruncatedOneTime.lean` |  |
| Theorem 5 | Four things together are enough for a highest point. | all rows; for a GumbelLEV no failure at the end of its own window | `families_four_things` | `TruncatedFour.lean` |  |
| Corollary 1 | With a failure at a known time and without a window, there is a highest point exactly if no single time explains every row. | all rows | `known_unwindowed_iff`, `between_unwindowed` | `TruncatedFour.lean` |  |
| Corollary 2 | The same without upper limits, with a failure at a known time and a unit watched from the start that is more than found failed. | no upper limits | `known_from_start_iff` | `TruncatedFour.lean` |  |
| Corollary 3 | The mirror image. | no lower limits | `known_to_end_iff` | `TruncatedFour.lean` |  |
| Theorem 9 | For a GumbelLEV with failures at the ends of their own windows before `e*`: with `Γ ≥ 0` the log-likelihood has no upper limit; with `Γ < 0`, or without such a failure, Theorems 1, 2, 5 and 6 hold as they stand. | all rows, `s* > e*` | `no_upper_limit_at_ends`; `ways_out_at_ends`, `best_iff_at_ends`, `four_things_at_ends` | `TruncatedEndFailureRises.lean`, `TruncatedEndFailure.lean` | Theorem 6 for such data: its proof finds members above the limit and then uses Theorem 2, which is here |
| Theorem 19 | The share of zeros and the law of the other rows come apart, and the best share is the weight of the zeros over that of the units watched from the start; if these all failed at 0 there is no highest point, and if there are none every share is as good. | `zi=True`; no unit only found failed, no window from the start with an upper limit | `zeros_split`, `zeros_best_iff`, `zeros_exists_iff`, `zeros_all_failed`, `zeros_no_matter` | `TruncatedShares.lean` |  |
| Theorem 20 | With a free share of zeros, a free share that never fails, or both, there is a highest point if the rows that are left have the four things of Theorem 5. | all rows and zeros; `zi=True`, `lfp=True` or both | `shares_best` | `TruncatedSharesBest.lean` |  |
| Theorem 21 | With a known hazard ratio Theorems 3, 4 and 4a hold, there is no highest point with late entry where the failures are not later than the middle of the time watched, and a GumbelLEV has no upper limit where `Γ`, its second sum times the ratio, is not below 0. | as in those theorems | `ratio_no_best_of_one_time` (its two parts are `no_upper_limit` and `near_zero_never_there`, for any steep law, which a law with a hazard ratio is), `ratio_no_best_of_flat`, `ratio_touch`, `ratio_no_best_early`, `ratio_no_upper_limit_at_ends` | `TruncatedOneTime.lean`, `TruncatedTouch.lean`, `TruncatedLateRatio.lean`, `TruncatedEndFailureRises.lean` |  |
| Theorem 9a | For every family of the page there are data on which the likelihood has two peaks: two closed and bounded sets that do not meet, each with its highest point inside and a lower rim. The data are an exact failure seen from a late start, units found failed and units still running, for the Gompertz too. | the data are given | `every_family_two_peaks` | `TruncatedEveryFamilyTilts.lean`, `TruncatedEveryFamily.lean`, `TruncatedTwoPeaks.lean`, `TruncatedTwoScales.lean` |  |
| Theorem 10 | For every `K` there are data, exact failures seen through windows, on which the Logistic's likelihood has `K` peaks: `K` rectangles, no two of which meet, each with its highest point inside and a lower border. There are data with two highest points. | the data are given | `logistic_many_peaks`, `logistic_two_highest` | `TruncatedManyPeaks.lean`, `TruncatedTwoHighest.lean` |  |
| Theorem 11 | Where no more than one point has a slope of zero and there is a highest point, a climb arrives there from any start above the highest limit. | as Theorem 1 | `climb_to_best`, `climb_from_anywhere` | `TruncatedClimb.lean` |  |
| Theorem 12 | Parts that cover the members, each with a ceiling below a lower bound of the log-likelihood at the fit and `ε`, show that nothing is more than `ε` above the fit; with that bound at or above every limit there is a highest point within `ε` of the fit (a). If every part has a ceiling below the best limit, or the log-likelihood falls all along a path from an edge or a corner to the member, no member reaches that limit and there is no highest point (b). | as Theorem 1 | `ceilings_prove_fit`, `ceilings_prove_none` | `TruncatedProven.lean` | part: that what the page writes down for a box, for steep members and for the tails are ceilings. The numbers, and the digits that the special functions are off by, are the program's |
| Theorem 13 (a) | Theorems 1 to 5 and the corollaries hold for the Gamma and the Beta, with their own laws that fall and rise, whatever failures are at the ends of their own windows. | as in those theorems | `gamma_beta_limits`, `gamma_beta_one_time`, `gamma_beta_touch`, `gamma_beta_flat`, `gamma_beta_four_things`, `gamma_beta_known_unwindowed`, `gamma_beta_known_from_start`, `gamma_beta_known_to_end` | `TruncatedOther.lean` |  |
| Theorem 13 (b) | With exact failures only, for the Gamma and the Beta, the log-likelihood is strictly concave, a point is a highest one exactly if the slope is 0 there, and there is one at most. If no single time explains every row there is a highest point exactly if every limit is ruled out, or the best one is reached at a law with one parameter 0 and the slope in that parameter is above 0 there. | exact failures in any windows | `gamma_beta_known_concave`, `gamma_beta_known_best_iff` | `TruncatedKnownOther.lean` |  |
| Theorem 14 (a) | What the InverseGaussian ends at on every way out, and that there is a highest point exactly if some member is as good as the best of that. | as Theorem 1 | `inverse_limits` | `TruncatedOther.lean` |  |
| Theorem 14 (b) | Theorems 3 and 4 hold for the InverseGaussian. | as in those theorems | `inverse_one_time`, `inverse_touch` | `TruncatedOther.lean` |  |
| Theorem 14 (c) | With exact failures only the InverseGaussian's log-likelihood is strictly concave; if no single time explains every row, some unit had no upper limit and some was watched from the start, there is one highest point and no other with a slope of 0. | exact failures in any windows; one without an end, one from the start | `inverse_known` | `TruncatedKnownOther.lean` |  |
| After Theorem 14 | For exact failures in any windows, not all explained by one time, the edges `v = 0` and `u = 0` have a best point, and the InverseGaussian has a highest point exactly if the log-likelihood rises inwards from it. | exact failures | `inverse_rises_inwards` | `TruncatedInverseRule.lean` |  |
| Theorem 15 (a) | What the BirnbaumSaunders ends at on every way out (`T`, the laws with `v = 0`, those with `u = 0`, and `u = v = 0` in any direction), and that there is a highest point exactly if some member is as good as the best of that. | as Theorem 1 | `saunders_limits` | `TruncatedSaundersLimits.lean` |  |
| Theorem 15 (b) | Theorems 3 and 4 hold for the BirnbaumSaunders. | as in those theorems | `saunders_window_one_time`, `saunders_window_touch` | `TruncatedSaundersLimits.lean` |  |
| After Theorem 15 | With exact failures and no windows the BirnbaumSaunders has a highest point exactly if the failures are not all at one time. | exact failures, no windows | `saunders_known_no_windows` | `TruncatedSaundersKnown.lean` |  |
| Theorem 16 (a) | What the Gompertz ends at on every way out (`T`, next to no failures, failure at entry or never), and that there is a highest point exactly if some member is as good as the best of that. | every window from the age 0 or later; no time explains every row, or one is touched from both sides and no row is an exact failure | `gompertz_limits` | `TruncatedGompertz.lean` |  |
| Theorem 16 (b) | There is a highest point if no time explains or is touched, and some unit without an upper limit failed at a known age, or was running at one after its entry and had failed by another. | as (a) | `gompertz_best_of_open_row` | `TruncatedGompertz.lean` |  |
| Theorem 16 (c) | Theorems 3 and 4 hold for the Gompertz. | as in those theorems, windows from the age 0 or later | `gompertz_window_one_time`, `gompertz_window_touch` | `TruncatedGompertz.lean` |  |
| Theorem 16 (d) | With exact failures and units still running only, and no window with an upper limit, at most one point has a slope of 0, and there is a highest point exactly if some unit failed and no single time explains every row. | as said | `gompertz_open_windows` | `TruncatedGompKnown.lean` |  |
| Theorem 17 (a) | On a triangle of the parameters the log-likelihood is at most the highest, over the corners, of the sum of the rows' planes: Gamma, Beta, InverseGaussian. | all rows, the edges included | `tilt_row_below_plane`, `tilt_below_corner` | `TruncatedPlanes.lean` |  |
| Theorem 17 (b) | The same for the BirnbaumSaunders. | all rows, the edges included | `saunders_row_below_plane`, `saunders_below_corner` | `TruncatedPlanes.lean` |  |
| Theorem 18 | Theorem 12 (a) for the Gamma, the Beta, the InverseGaussian, the BirnbaumSaunders and the Gompertz. | as Theorems 13 to 16 | `ceilings_prove_other_fits` | `TruncatedProven.lean` | part: as Theorem 12; that the planes of the triangles are ceilings is Theorem 17. The numbers are the program's |
| Lemma E1 | Where the climb of a concave regression likelihood ended, with the second slope regular and the slope small, there is a highest point; any highest point is within `1.39 λ` of there, and nothing is more than `1.39 λ²` higher. The page's numbers `c` do what the lemma asks: a flat Weibull or Gumbel, a flat LogNormal or Normal, and the law `exp (-η v)` in a window. | exact failures, ranges and units still running, of the flat laws | `climb_end`; `weibull_keeps`, `weibull_range_keeps`, `lognormal_known_keeps`, `lognormal_range_keeps`, `lognormal_running_keeps`, `shut_window_keeps`, `open_right`, `open_left` | `TruncatedClimbEnd.lean`, `TruncatedClimbRows.lean` |  |
| "There is a maximum: one law is enough" | If the flat laws are the only way out and some law has a log-likelihood above `f(k₀) + 1.39 λ²`, there is a maximum. | any continuous log-likelihood | `one_law_is_enough` | `TruncatedTopProves.lean` |  |
| Lemma E2 | Under Lemma E1 with exact failures only, each with an entry or in a window, the slope `T` at the top of the flat laws is within `5.4 κ S` of that where the climb ended; so where `T` is further below 0 than that, no normal law with these covariates has the highest likelihood. | exact failures; ages from 0 on | `slope_at_top`, `no_highest_point` | `TruncatedSlopeAtTop.lean`, `TruncatedTopProves.lean`, `TruncatedMoments.lean` |  |

### truncated_1_7

What was tried and found: [`notes/truncated_1_7.md`](notes/truncated_1_7.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 6 (a) | If the highest limit is that of a law `exp(-Hy)` and `D_+ > 0`, there is a highest point; and the mirror image. | all rows, the four laws | `best_beside_fall`, `best_beside_rise` | `TruncatedBestNear.lean` |  |
| Theorem 6 (b) | The same next to the flat law, if `D_0(b) > 0` for some `b` that gives the units without a window their shares. | all rows | `best_beside_flat` | `TruncatedBestFlat.lean` |  |
| Theorem 6 (c) | The same with only two-sided windows, if the mean squares over the windows are the greater. | two finite limits on every window | `best_beside_flat_square` | `TruncatedBestFlat.lean` |  |
| Theorem 7 | For the Weibull, the LogNormal, the Gumbel and the Normal there is a highest point exactly if the failures' mean is later than the middle of the time watched, and no single time explains every row. | late | `late_best_iff` | `TruncatedBestLate.lean` |  |
| Theorem 7, one point | For the Weibull and the Gumbel a point with both slopes 0 is above all others, also where some were watched from the start. | failures and running units, no upper limits | `forward_flat_best` | `TruncatedBestLate.lean` |  |
| Theorem 7, from the start | Where some were watched from the start there is a highest point exactly if no single time explains every row. | the same, one of them from the start | `known_from_start_iff` | `TruncatedFour.lean` |  |
| Theorem 7, the mirror image | The same turned round, for the Normal and the LogNormal; a failure may be at the end of its own window. | failures and units found failed, no lower limits, every window with an end | `early_best_iff` | `TruncatedBestLate.lean` |  |
| Theorem 7, the mirror image for the GumbelLEV | It is the Gumbel of the ages turned round, with the page's other condition: the failures' mean is later than the earliest time watched. | the same | `lev_best_iff` with `gumbel_exists_late` and `gumbel_exists_start`, `gumbel_top_is_best` | `LateGumbel.lean` |  |
| After Theorem 7a | For any of the four laws there is a highest point exactly if no single time explains every row and some member is as high as `d log(d / T) - d`. | late | `late_reaches_iff` | `TruncatedBestLate.lean` |  |
| Before Theorem 7a | For the Logistic, the LogLogistic and the GumbelLEV `D > 0` is enough. | late, no single time explains every row | `tilt_enough` | `TruncatedBestHazards.lean` |  |
| Theorem 7a | With one entry age: one peak at most for the Logistic and the LogLogistic, and a highest point exactly if `D > 0` and no single time explains every row. | late, one entry age | `logistic_best_iff_page`, `loglogistic_best_iff_page`, `logistic_top_best`, `loglogistic_top_best` | `LogisticEntry.lean` |  |
| Theorem 7b | `D > 0` is not needed with two entry ages for the Logistic, nor with one for the GumbelLEV. | the page's two data sets | `logistic_beyond`, `largest_beyond` | `TruncatedBestBeyond.lean` |  |
| Theorem 7c | With `D < 0` every member outside the page's `K` is below `B`, `K` is closed and bounded, and there is a highest point exactly if the highest value on `K` is at least `B`. | late, no single time explains every row, ages counted from the first entry | `compare_iff` | `TruncatedBestCompare.lean` |  |
| Theorem 7d (a) | `D` is not 0 if all ages and weights are fractions. | late | `tie_never` | `TruncatedBestTie.lean` |  |
| Theorem 7d (b) | With `D = 0`: a highest point if `C > 0`; and Theorem 7c with some other least `ω` if `C < 0`. | late, no single time explains every row; for `C < 0` the ages counted from the first entry | `tie_above`, `tie_below` | `TruncatedBestTie.lean` |  |
| Theorem 7e | With two entry ages the LogLogistic can have two peaks: one with a shape below 3 and one with a shape above 3, both above `log 0.35`, and every member with the shape 3 is below that. | the page's data set | `logistic_two_peaks` | `TruncatedBestTwoPeaks.lean` |  |
| Theorem 8, one point | For the Normal and the LogNormal a member with a slope of zero is a highest point, and there is no other highest point and no other member with a slope of zero. | failures at known times, any windows | `normal_windows_one` | `TruncatedBestWindows.lean` |  |
| Theorem 8, `B = -∞` | If no law `exp(-Hy)` can be one in every window there is a highest point. | the same, no single time explains every row | `normal_windows_open` | `TruncatedBestWindows.lean` |  |
| Theorem 8 | Else `B` is reached at some `H` above 0, below 0 or 0, and at any such `H` there is a highest point exactly if the sum of the squares is below that of the means of `y²` under `exp(-Hy)` cut to the windows. | the same | `normal_windows_best_iff`, `normal_windows_best_iff_at`; `limits_are_tilts`, `tilt_reached`, `balance` | `TruncatedBestWindows.lean`, `TruncatedBestTilt.lean` |  |

### truncated_late_normal

What was tried and found: [`notes/truncated_late_normal.md`](notes/truncated_late_normal.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 8a, step 1 | `0 < N < 1`, `N² < e < N < 2 e` at every `v`, and `K̇` rises. | - | `curve_sizes`, `Kdot_mono` | `TruncatedLateNormalCurve` |  |
| Theorem 8a, step 2 | `0 < D < τ² / M` at every other `v`. | - | `curve_between` | `TruncatedLateNormalCurve` |  |
| Theorem 8a, step 3 | Where both slopes are 0 the second slope is below 0 in every direction, and such a place is higher than any other. | failures, one at least, and units still running, weights, ties, each watched from an age of its own or all along | `late_normal_bend_neg`, `late_normal_ridge_best` | `TruncatedLateNormalRidge` |  |
| Theorem 8a | The log-likelihood of a Normal or a LogNormal has one place with the slope 0 at most, and it is higher there than at any other. | the same | `late_normal_flat_is_best`, `late_normal_one_flat`, `late_lognormal_flat_is_best`, `late_lognormal_one_flat` | `TruncatedLateNormalPeak` |  |
| `one_peak.py`: `_BEND` | The third derivative of the log of the normal's survival function is never more than 0.3 in size. | - | `hazard_bend_small` | `TruncatedLateNormalBend` |  |
| `one_peak.py`: a zero beside the fit | Where the two conditions on the circle hold there is a best answer, and the log-likelihood of the fit is at most `short² / (2 (1 - K r))` below it. | the same | `late_normal_beside`, `late_lognormal_beside` | `TruncatedLateNormalBeside` | the allowances for rounding (`lost`, `blurred`) |

### truncated_open_bounds

What was tried and found: [`notes/truncated_open_bounds.md`](notes/truncated_open_bounds.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1, "the four are reached", `X_+(H)` | For every rate `H` there are members, with the location going down without end, whose log-likelihood tends to that of the falling law. | all four kinds, any windows, the falling law not ruled out | `open_falling_reached` | `TruncatedOpenBounds.lean` | A part of Theorem 1: that nothing ends higher, and that `T` and `A` are reached |
| Theorem 1, the same for `X_-(H)` | The mirror image, with the location going up. | the rising law not ruled out | `open_rising_reached` | `TruncatedOpenBounds.lean` | As above |
| Corollary, the law that falls | If twice the distance from the least upper bound of the log-likelihood to that of `X_+` is below the critical value, the allowed locations and the times by which any given share has failed have no lower end, the chance to outlive any given age comes as near to 0 as one likes, and the spreads of the normal law and the smallest value's have no upper end. | the falling law not ruled out | `open_bounds_falling`; for `alpha`, `beta` and the times of a law of the log `open_bounds_falling_log` | `TruncatedOpenBounds.lean` |  |
| Corollary, the law that rises | The mirror image, with the normal law and the largest value's for the spreads. | the rising law not ruled out | `open_bounds_rising`; for `alpha` and the times of a law of the log `open_bounds_rising_log` | `TruncatedOpenBounds.lean` |  |

### truncated_regressions

What was tried and found: [`notes/truncated_regressions.md`](notes/truncated_regressions.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The tangent plane of a concave function is a ceiling. |  | `tangent_is_ceiling` | `TruncatedRegressionsCells.lean` |  |
| Lemma 2 | For a convex closed function the values at the points and the steepest slopes are a ceiling; the steepest slope is the same from any point. |  | `corners_are_ceiling`, `steepest_everywhere` | `TruncatedRegressionsCells.lean` |  |
| Lemma 3 | A row that is not an exact failure adds at most 0; a mix of two ceilings is a ceiling. | Any row | `range_adds_at_most_zero`, `mix_is_ceiling` | `TruncatedRegressionsRows.lean`, `TruncatedRegressionsCells.lean` |  |
| `J_AB` | It is convex, its slope is the mean, its steepest slope is `B`. |  | `J_convex`, `J_slopes`, `J_steepest` | `TruncatedRegressionsRows.lean` |  |
| Lemma 4 | What a row adds under the logistic law, with `log b` 0 or 1 times. | Any row | `logistic_row` | `TruncatedRegressionsLogistic.lean` |  |
| Its ceilings | Those of `-ζ` (every `p` from 0 to 1), `ζ`, `J`, `-J` and `log b`. |  | `zeta_is_largest`, `neg_zeta_ceiling`, `zeta_ceiling`, `J_ceiling`, `neg_J_ceiling`, `log_shape_ceiling` | `TruncatedRegressionsLogistic.lean` | That the slope along a direction with `b` still is a whole number times `μ`, which is about rounding. |
| The row, smallest value | It is `[μ + b s] - H_ls + [g(t_se)] - [g(t_lr)]`. | Any row; and an Exponential, `b = 0` with a hazard constant in the age `v` | `smallest_row`; `exponential_row` | `TruncatedRegressionsSmallest.lean`, `TruncatedRegressionsHeld.lean` |  |
| Lemma 5 | `g` and `χ` rise and are concave, with their bounds. |  | `smallest_lemma5` | `TruncatedRegressionsSmallest.lean` |  |
| Lemma 6 | The tangent of minus the hazard, and the slope from the point with `H0 = 1`. | `b > 0`, any entry; and any `b`, 0 included, with a finite entry | `hazard_tangent`, `hazard_tangent_slope`; `hazard_tangent_any` | `TruncatedRegressionsSmallest.lean`, `TruncatedRegressionsHeld.lean` |  |
| Lemma 7 | The three ceilings of a range. |  | `range_tangent`, `range_ceiling`, `range_ceiling_from_edge` | `TruncatedRegressionsSmallest.lean` |  |
| Lemma 8 | The three ceilings of a window with an end. | `b > 0`, any entry, any start of the range, `-∞` too; and any `b`, 0 included, with a finite entry | `window_tangent`, `window_ceiling`, `window_split`, `hazard_corner_ceiling`, `hazard_corner_ceiling_start`, `window_logs`; `window_tangent_any`, `window_split_any` | `TruncatedRegressionsWindow.lean`, `TruncatedRegressionsHeld.lean` |  |
| Lemma 9 | An exact failure on a cell whose directions leave `b` alone. | `b > 0`, any entry; and any `b`, 0 included, with a finite entry | `exact_failure_held`, `exact_failure_held_concave`; `exact_failure_held_any` | `TruncatedRegressionsWindow.lean`, `TruncatedRegressionsHeld.lean` |  |
| The row, normal | It is the log of an integral of `e^-(q v²/2 + μ v)` over the range less that over the window. | Any row | `normal_row` | `TruncatedRegressionsNormalRows.lean` |  |
| Lemma 10 | `I_AB` is convex and closed (strictly convex too), with its gradient and steepest slope; the ceilings of a range and a window. |  | `logWhole_convex`, `logWhole_strict`, `logWhole_closed`, `logWhole_gradient`, `logWhole_steepest`, `normal_range_ceiling`, `normal_window_ceiling` | `TruncatedRegressionsNormal.lean`, `TruncatedRegressionsOnePeak.lean`, `TruncatedRegressionsNormalRows.lean` |  |
| Lemma 11 | The normal hazard is convex, rises, and `h - z h' > 0`. |  | `normal_hazard` | `TruncatedRegressionsNormalRows.lean` |  |
| Lemma 12 | A unit that ran from `l` to `s`. | A window without an end; late entry or none | `ran_on`, `ran_on_ceiling`; `ran_on_start`, `ran_on_start_numbers`, `ran_on_start_line` | `TruncatedRegressionsNormalHazard.lean`, `TruncatedRegressionsHeld.lean` |  |
| Lemma 13 | A unit that failed between `s` and `e`. | A window without an end | `failed_between`, `capK_eq`, `capK_ceiling`, `capSlope_level`, `capK_steepest` | `TruncatedRegressionsNormalHazard.lean` | For `s = -∞` that the slope used is the *steepest*; the ceiling, which is what a proof uses, holds there too. The bound by trapezoids where the two ends are close. |
| Theorem 1 | Ceilings of the rows, times the weights, add up to one of the log-likelihood. | Any rows and weights above 0, each law on cells in its own coordinates | `likelihood_ceiling` (logistic, `(k, b)`), `small_likelihood_ceiling`, `normal_likelihood_ceiling`, `exponential_likelihood`, `coordinates_reach_all`, `le_of_ceiling` | `TruncatedRegressionsRows.lean`, `TruncatedRegressionsHeld.lean`, `TruncatedRegressionsCells.lean` |  |
| Theorem 2 | The cells cover the half-space, and a cut leaves nothing out. | Any number of coefficients; `b` free or held | `cells_cover`, `cells_cover_held`, `cut_points`, `cut_ways`, `cut_point_way` | `TruncatedRegressionsCover.lean` |  |
| Formula (1) | A square over an interval, with any `0 < ε < 1`. |  | `square_between` | `TruncatedRegressionsNear.lean` |  |
| Lemma 14 | Logistic: how far the second slope can move on the ellipsoid. | Any row | `ellipsoid_moves`, `ellipsoid_ends`, `zeta_bend`, `log_bend`, `varIn_falls` | `TruncatedRegressionsNear.lean` |  |
| Lemma 15 | Smallest value: the same. | Any row with `b > 0`; and an Exponential, `b` held at 0, from a finite age | `hazard_bend`, `hazard_bend_bound`, `range_bend`, `hazard_within`, `range_bend_bound`; `exponential_bend` | `TruncatedRegressionsNearLaws.lean`, `TruncatedRegressionsHeld.lean` |  |
| Lemma 16 | Normal: the same, as a covariance matrix. | Any row | `normal_bend`, `normal_bend_bound` | `TruncatedRegressionsNearLaws.lean` |  |
| Theorem 3 | With every second slope below 0 the log-likelihood is strictly concave there, and a mix of tangents whose slopes cancel bounds it. |  | `concave_next_to_fit`, `tangent_mix_bound` | `TruncatedRegressionsCells.lean` | That a matrix has no eigenvalue at or above 0 is written as: its form is below 0 in every direction. |
| Theorem 4 | (1) A fit is short by at most the gap. (2) There is a best answer. | (1) any function, (2) any continuous one, on `b > 0` or on any set of parameters, such as all `k` with `b` held; the log-likelihoods are continuous | `verified_gap`, `verified_exists`; `verified_gap_any`, `verified_exists_any`; `likelihood_continuous`, `exponential_likelihood` | `TruncatedRegressionsCells.lean`, `TruncatedRegressionsHeld.lean` |  |
| Theorem 5 | There is none. | Any function, on the same sets | `no_highest_of_cells`; `no_highest_of_cells_any` | `TruncatedRegressionsCells.lean`, `TruncatedRegressionsHeld.lean` |  |
| Lemma 17 | The slopes of a row as sums of parts, and between which numbers each part is on a cell. | Any row, the three laws, an Exponential too; ages at least 0 where the page asks it; the least `b` of a cell may be 0 | `logistic_slopes`, `logistic_parts`; `smallest_slopes`, `smallest_parts`, `start_least`, `exponential_slope`; `normal_slopes`, `normal_means_fall`, `means_finite`, `ran_on_slopes` | `TruncatedRegressionsSlopes.lean` |  |
| Lemma 18 | The slopes far out, by groups. | Logistic and smallest value, as there | `logistic_tail_up`, `logistic_tail_down`, `oneLess_between`, `smallest_tail`, `smallest_slope_tail`, `slope_by_groups` | `TruncatedRegressionsTails.lean` |  |
| After Lemma 18 | The two criteria by which a slope is above 0 all over a cell, and the finitely many numbers that decide the second with one covariate. |  | `above_by_one_group`, `above_by_sides`, `stretch_above`, `beyond_above` | `TruncatedRegressionsTails.lean` |  |
| Theorem 6 | (a) A rule that explains every row and an exact failure: no upper limit; a rule with room and no exact failure: as near to 0 as one likes. (b) A mix of the covariates that pushes no unit against its row: it rises for ever. No best answer. | Any rows and windows, the three laws | `no_limit_if_rule`, `none_if_rule_with_room`, `rises_along`, `none_if_one_way` | `TruncatedRegressionsNone.lean` |  |
| Lemma 19 | An exact failure adds at most `C + log(1 + b) + log(1 + abs(z_s))`. | The three laws | `exact_adds_at_most` | `TruncatedRegressionsBounds.lean` |  |
| Theorem 7 | Three things that are enough for a best answer. | Any rows and windows, the three laws | `best_of_three`, `level_compact` | `TruncatedRegressionsEnough.lean` |  |
| Corollary 1 | Exact both ways: there is one exactly if no rule explains every row. | The same, with units without a window that tell the covariates apart | `best_iff_no_rule` | `TruncatedRegressionsEnough.lean` |  |
| Corollary 2 | Late entry only. | The three laws | `best_late_entry` | `TruncatedRegressionsEnough.lean` |  |
| Corollary 3 | No windows: exact both ways. | The three laws | `regression_best_iff_no_windows` | `TruncatedRegressionsEnough.lean` |  |
| Theorem 8 | With the shape held 1 of Theorem 7 is enough, and without windows it is exact. | Any shape held above 0 and any of the three laws; an Exponential is `smallF` with 1 | `held_best_of_one`, `held_none_if_one_way`, `held_best_iff` | `TruncatedRegressionsEnough.lean` |  |
| Theorem 9 | Zero-inflated: a sum of two log-likelihoods without a common parameter, best exactly if both are, and the first is concave. | Any of the three laws and links | `zero_splits`, `zero_best_iff`, `zero_short_by`, `binary_concave` | `TruncatedRegressionsZeros.lean` |  |
| Theorem 10 | A point with the slope 0 is higher than every other: (a) smallest value, failures and running units with late entry; (b) normal, failures in any windows; (c) no windows. | As there | `one_peak_followed`, `one_peak_normal`, `one_peak_no_windows`, `one_peak` | `TruncatedRegressionsOnePeak.lean`, `TruncatedRegressionsClimb.lean` |  |
| Corollary 13 | With the shape held the log-likelihood of (a) is strictly concave. | Any shape held above 0 | `one_peak_held` | `TruncatedRegressionsOnePeak.lean` |  |
| Theorem 11 | Exactly when there is a best answer: no mix as in Theorem 6 (b), no rule, and a rise from the best law at the edge, if there is one. | (a) smallest value, failures and running units with late entry; an Exponential, by the first alone; (b) normal, failures in any windows | `late_best_iff`, `late_edge_is_the_limit`, `exponential_late_best_iff`; `normal_edge_best_iff`, `edge_is_the_limit`, `edgeRise_is_the_slope` | `TruncatedRegressionsEdgeSmall.lean`, `TruncatedRegressionsLateBest.lean`; `TruncatedRegressionsEdge.lean`, `TruncatedRegressionsEdgeNormal.lean`, `TruncatedRegressionsEdgeBest.lean` |  |
| Theorem 12 | There are regressions with a covariate whose likelihood has more than one peak. | For each of the three laws, and as many peaks as one likes: units found failed and units still running, whole counts, some in windows shut at both ends | `more_peaks`, `more_peaks_three_laws` | `TruncatedRegressionsPins.lean`, `TruncatedRegressionsMorePeaks.lean` | The page's own data (failures at known ages through windows). |
| Theorem 13 | A climb goes to the best answer. | The kinds of Theorem 10 with 1 to 3 of Theorem 7, or as under Theorem 11; any smooth parameters | `climb_to_best_of_three`, `climb_arrives`; `late_climb_arrives`, `normal_climb_arrives` | `TruncatedRegressionsClimb.lean`, `TruncatedRegressionsLateBest.lean`, `TruncatedRegressionsEdgeBest.lean` |  |
| Theorem 14 | No flat way and no window with an upper end: there is a best answer if no rule explains every row and no mix is as in Theorem 6 (b), and with a failure at a known age only then. | Weibull, any rows | `ph_best_of_no_way` | `EveryLimit`* |  |
| Corollary 4 | One unit watched from the start that failed at a known age is enough for that. | Weibull | `ph_best_iff_one_from_start` | `LateEntryAny`* | A range from an age after the start in its place: that is `ph_best_of_no_way`. |
| Corollary 5 | Units in groups: when there is no flat way. | Weibull | `flat_way_of_groups` | `TruncatedRegressionsCurve.lean` |  |
| Theorem 15 (a) | Every unit came late: at the shape 0 the log-likelihood is strictly concave with one highest point, and there is a best answer exactly if some regression reaches it. | Weibull | `edge_strictly_concave`, `edge_one_best`, `ph_best_iff_reaches_edge` | `TruncatedRegressionsEven.lean`, `LateEntryAny`* |  |
| Theorem 15 (b), (c) | A slope above 0 there is enough, and is not needed. | Weibull; the page's sample | `ph_best_of_rises`, `edge_falls_yet_best` | `LateEntryAny`*, `TruncatedRegressionsLateSample.lean` |  |
| Theorem 16 | No rare way and no flat way, any windows. | Weibull | `ph_best_of_no_way` | `EveryLimit`* |  |
| Corollary 6 | Groups with a unit each that is not right truncated. | Weibull | `groups_best_iff_no_rule` | `Groups`* |  |
| Theorem 17 | Groups, any windows: the curve has a highest point, and there is a best answer exactly if the middles are as they should be there. | Weibull | `shapeBest_highest`, `groups_best_iff`, `shapeBest_groups` | `Groups`* |  |
| Corollary 7 | One sample of right truncated failures: a sum above 0 is enough, and is not needed. | Weibull; the page's sample | `right_only_best`, `right_only_not_needed` | `TruncatedRegressionsRightOnly.lean` |  |
| Corollary 8 | The same as Theorem 17 with the shape held. | Weibull | `best_at_shape_iff` | `Groups`* |  |
| Lemma 20 | The way behind a sequence. |  | `way_behind` | `EveryLimit`* |  |
| Theorem 18 | Every limit, smallest value: (a), (b), (c), and finitely many ways. | Weibull, any rows, full rank | `way_is_limit`, `runs_off_to_a_way`, `ph_best_iff_reaches_every_limit`, `finitely_many_ways` | `EveryLimit`* |  |
| Corollary 9 | Units in groups, whenever they came; the curve falls to minus infinity; with late entry it goes to its value at the shape 0. | Weibull | `groups_best_iff_any`; `curveAt_falls` (any covariates), `shapeBest_to_zero`, `curveAt_continuous`, `curveAt_highest`, `late_groups_best_iff` | `EveryLimit`*, `TruncatedRegressionsCurve.lean` |  |
| Corollary 10 (a), (b) | One covariate that is a number: when there is no rare way; the three limits, and the two curves that decide. | Weibull; in (b) every unit was alive at some age and its window has an upper end, which is a little more than the page's failures | `line_no_rare_way`, `line_best_iff_no_rule`; `line_rare_limits`, `line_best_iff` | `TruncatedRegressionsLine.lean` |  |
| Corollary 10 (c) | Two signs that are enough, and are not needed. | Weibull; the page's sample | `line_best_of_next`, `line_best_of_all_rare`, `line_sign_not_needed` | `TruncatedRegressionsLine.lean`, `TruncatedRegressionsMiddle.lean` |  |
| Corollary 11 (a), (b) | A rule and no failure at a known age: none if the rule has room; without windows none, but for one kind of data, and then never a single one. | Weibull | `none_if_rule_loose`; `rule_no_windows_none`, `rule_tight_never_single`, `rule_tight_example` | `EveryLimit`*, `TruncatedRegressionsRule.lean` |  |
| Corollary 11 (c) | With late entry there can be one. | Weibull; the page's two samples | `rule_yet_best`, `rule_yet_best_covariate` | `TruncatedRegressionsRuleBest.lean` |  |
| Theorem 19 | The logistic law's limits, of the tail ways, the flat way and the steep ways: (a) each is reached, (b) the log-likelihood runs off to nothing higher, (c) there is a best answer exactly if some regression reaches them all. | Any rows, full rank | `logistic_limits_reached`, `logistic_runs_off`, `logistic_best_iff_reaches` | `TruncatedRegressionsWayRows.lean`, `TruncatedRegressionsFlatRows.lean`, `TruncatedRegressionsSteep.lean`, `TruncatedRegressionsEveryLogistic.lean` |  |
| Theorem 20 | The same for the normal law, with the exponential and the steep ways. | Any rows, full rank, no mix as in Theorem 6 (b) | `normal_limits_reached`, `normal_runs_off`, `normal_best_iff_reaches` | `TruncatedRegressionsNormalFar.lean`, `TruncatedRegressionsNormalRates.lean`, `TruncatedRegressionsSteep.lean`, `TruncatedRegressionsEveryNormal.lean` |  |
| Corollary 12 | Two groups of ten failures at known ages, and neither the LogNormal nor the LogLogistic has a best answer. | The page's data | `takeover_lognormal_none`, `takeover_loglogistic_none`, `takeover_data` | `TruncatedRegressionsTakeover.lean` |  |
| Theorem 21 | With late entry only: `K` groups, a best answer and `K` peaks at least. | Weibull, for every `K` | `group_peaks`, from `bump_flat`, `bump_line`, `bump_up` | `TruncatedRegressionsBump.lean`, `TruncatedRegressionsGroupPeaks.lean` |  |
| Lemma 21 | The corners are enough, and how many equalities they have. | Rare, flat and steep ways of the Weibull; tail ways of the logistic law; steep ways of the logistic and the normal law | `corners_enough`, `corner_vectors`, `corner_vectors_cone`; `rare_corners_enough`, `flat_corners_enough`, `steep_corners_enough`; `tail_corners_enough`, `logistic_rule_corners_enough`, `normal_rule_corners_enough`; and `..._vectors` for each | `TruncatedRegressionsCorners.lean`, `TruncatedRegressionsCornersPH.lean`, `TruncatedRegressionsCornersLaws.lean` |  |

### uniform_any

What was tried and found: [`notes/uniform_any.md`](notes/uniform_any.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The log-likelihood is the sum of the logs of the lengths of the ranges in `[a, b]` less that of the windows; it is minus infinity where a row is impossible. | any rows | `uniform_log_lik`, `lik_eq_zero` | `UniformAnyDefinitions` | A law that begins at a known age that is the end of its own window (`Row.Clear`): that window has no length there, and the density has no value. Theorems 1, 4 and 5 leave this case out too. |
| Theorem 1 | On failures alone the best Uniform goes from the first to the last; the best `a` is one only, and the best `b` if some window ends after it; else every later `b` is as good; with a window that ends at the first failure there is no upper limit. | failures at known ages, in any windows | `failures_best`, `failures_first_only`, `failures_last_only`, `failures_level`, `failures_no_limit` | `UniformAnyFailures` |  |
| Theorem 2 | With a share that fails, the ends are still the first and the last failure, with a share of their own; without late entry and without an end of a window one share only is best. | failures in any windows, units still running, entered at any age | `share_ends`, `share_one_best` | `UniformAnyShare` |  |
| Theorem 3 | Without windows the log-likelihood is concave in `(u, v)`. | any rows without windows | `no_windows_concave` | `UniformAnyNoWindows` |  |
| Theorem 3 (a) | If `β < α`, every law between the two has the likelihood 1, and there are many. | the same | `no_windows_level`, `no_windows_many` | `UniformAnyThree` |  |
| Theorem 3 (b) | If `α = β`, there is no upper limit with a failure at that age; without one every narrow enough law with the best share before it is a best answer, so none is the only one. | the same | `one_age_no_limit`, `one_age_every_narrow`, `one_age_none_single` | `UniformAnyOneAge` |  |
| Theorem 3 (c) | If `α < β` and a unit failed at a known age or between two finite ages, there is exactly one best answer. | the same | `no_windows_one_best` | `UniformAnyThree` |  |
| Theorem 3 (d) | If all units are found failed or still running, there is exactly one where the mean age of the first is above that of the second, and none otherwise. | the same | `no_windows_censored_one_best`, `no_windows_censored_none` | `UniformAnyThree` |  |
| Theorem 4 | With failures and units still running the first failure is the best `a` at every `b`, and the only one at which the data are possible; there is a best answer if some failure's window does not end; one only without late entry and without ends of windows. | failures in any windows, units still running, entered at any age | `running_first_best`, `running_first_only`, `running_exists`, `running_one_best` | `UniformAnyRunning` |  |
| Theorem 5 | There is a best answer exactly if some law is at least as likely as every limit of the likelihood along the three kinds of laws. | any rows, `α < β`, no failure at `α` that is the end of its own window | `best_iff_above_limits` | `UniformAnyLimits` |  |
| Theorem 6 | While `a` and `b` stay between two neighbours the log-likelihood is `f(b) + g(a) - M log(b - a)` and a constant; a best answer there has `f' = M / (b - a)`, `g' = -M / (b - a)`. | any rows | `cell_formula`, `cell_best` | `UniformAnyCells` |  |
| Theorem 7 | The ceiling over a figure with finitely many corners, also with one maximum for each part of the units. | any rows | `uniform_ceiling`, `uniform_ceiling_one` | `UniformAnyCeiling` |  |
| Boxes | The laws of a box lie in the figure of its four corners, so the ceiling holds there; between two ends an end past the box is as good as none. | any rows | `box_mem`, `uniform_box_ceiling`, `high_past`, `low_past` | `UniformAnyCeiling` |  |
| Theorem 8 (a) | On a ray from `(0, 0)` with `b ≥ B` a unit with an end of its window adds a constant, so the ceiling needs the two other corners alone. | any rows | `ray_constant`, `corner_ceiling` | `UniformAnyRays` |  |
| Theorem 8 (b) | The same for `(0, 1)` and `a ≤ A`. | any rows | `ray_constant'`, `corner_ceiling'` | `UniformAnyRays` |  |
| Theorem 8 (c) | Where both hold, a unit with both ends of its window adds a constant. | any rows | `both_constant` | `UniformAnyRays` |  |
| Theorem 8 (d) | The ceiling for units with and without an end of their window together, and its mirror image. | any rows | `corner_ceiling_both`, `corner_ceiling_both'` | `UniformAnyRays` |  |
| Theorem 9 | If the matrix has no positive eigenvalue, the log-likelihood is concave on the set and below its tangent there. | any rows | `uniform_concave`, `uniform_below_tangent` | `UniformAnyBends` |  |
| At a limit | A range may be left out of the sum, which is then no lower. | any rows | `leave_out` | `UniformAnyBends` |  |
| Theorem 10 (a) | Beyond all ends every law is below its limit for `b → ∞` where each window without an end is that of a unit still running, one of them after `α`; and the mirror image. | any rows, `α < β` | `below_far_limit`, `below_far_limit'` | `UniformAnyNone`, `UniformAnyMirror` |  |
| Theorem 10 (b) | Next to `a = α` every law of the box is below its limit where the slopes add up; and the mirror image. | any rows, `α < β` | `below_start_limit`, `below_start_limit'` | `UniformAnyNone`, `UniformAnyMirror` |  |
| Theorem 10 (c) | If every law is below some limit, there is no best answer. | any rows, `α < β` | `none_best` | `UniformAnyNone` |  |
| When all agree with one age, with windows | If one age explains every row and a unit failed at it, the likelihood has no upper limit, so there is no best answer; failures at one age alone have none. If ranges alone hold a stretch of ages, every law on it has the likelihood 1, the highest, and there are many. | any rows, in any windows | `one_age_windows_no_limit`, `one_age_windows_none`, `failures_one_age_none`, `one_age_windows_level`, `one_age_windows_many` | `UniformOneAgeWindows` | (With windows, no known age, and no room between a start and an end, Theorem 5 says when there is one.) |

### weibull_direct_any

What was tried and found: [`notes/weibull_direct_any.md`](notes/weibull_direct_any.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The known fact (Banach 1938) | A symmetric form of three vectors that is at most `Λ` in size along one direction three times is so along any three. | any numbers of parameters | `weibullAny_cubic_mixed` | `WeibullAnyNear.lean` |  |
| Theorem 1 | With `ρ ≥ 2 abs(s)`, the ball in the domain and `Λ ρ ≤ 1/2` there is exactly one flat point in the ball, a peak; how far it is and how much higher; and Newton's steps go to it with the page's errors. | any function of finitely many numbers with continuous third slopes on an open set | `weibullAny_near_enough` | `WeibullAnyNewton.lean` |  |
| Lemma 1 | `m`, `V` and `K` are the mean, the variance and the third central moment of the log age in a stretch; `V` falls, its slope is `K`, and `abs(K) ≤ min(τ, 2/b) V`. | any stretch, also from the start | `weibullAny_stretch` | `WeibullAnyStretch.lean` |  |
| Lemma 2 | The three slopes of `log(1 - e^(-z))` in `log z`, and their bounds, 0.42 and 0.43 among them. |  | `weibullAny_chance_slopes` | `WeibullAnyNumbers.lean` |  |
| Theorem 2 | In the ball the third slope along any direction is at most the page's `Λ`, from one look at its middle. | any rows | `weibullAny_third`; with Theorem 1 `weibullAny_look` | `WeibullAnyLook.lean` |  |
| Theorem 3 | About each peak at which `J` is positive definite all places near enough pass, for every `ρ` from `2 abs(s)` to some `ρ₁`. | any rows | `weibullAny_passes` | `WeibullAnyPasses.lean` |  |
| Theorem 4, right | When the search ends, the highest of the peaks found is the best Weibull, and every best one is among them. | any rows, any ceilings that are right | `weibullAny_search_right`; for any tests `weibullAny_frame_right` | `WeibullAnyWhole.lean`, `WeibullAnySearch.lean` | That the peaks are found only to within the error of the steps |
| Theorem 4, the end | Every such search ends, under the page's four assumptions. | as above, with ceilings within a constant times the square of the length | `weibullAny_search_ends`; for any tests `weibullAny_frame_ends` | the same | That the ceilings of Theorem 10 of `counting_peaks.rst` are that near, and how the two signs are shown: Lean takes the signs themselves |

### weibull_direct_late

What was tried and found: [`notes/weibull_direct_late.md`](notes/weibull_direct_late.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 (a), (b) | A shape is the best one, with some scale, exactly if it is above 0 and the mean log age under watch, weighted by `exp (b t)`, is the mean log age of the failures. With its best scale the log-likelihood is `-r log I(b)` and a number, and there is one peak at most. | A | `late_shape_iff`; `eq_ridge`, `le_ridge`; `one_top_followed`, `top_is_best_followed`; the slope of `F` is `hasDeriv_tiltMean` | `LateLook`, `LateEntry`, `TiltedMean` |  |
| Theorem 1 (c) | When there is a best one. | A | `best_iff_from_start`, `best_iff_late` | `LateEntry` |  |
| Lemma 1 | The curvature of `F` is at most `R + 3/b` times its slope, `R` times if all units entered late. | A | `third_tail`, `third_bounded` | `TiltedMean` |  |
| Theorem 2 | One look says how far off the best shape is, and that there is one. | A, `q ≤ 1/2` | `late_look_start`, `late_look_late`; the round numbers `1.39 q / k` and `0.24 q b`: `SlowBend.look'`, `late_look_share` | `LateLook`, `OneLook`, `LateLastShape` |  |
| Theorem 3 | Newton's steps from `q ≤ 1/4` go to the best shape, and `q` falls to 0.73 of its square. | A | `late_steps_start`, `late_steps_late`, `SlowBend.steps` | `LateLook`, `OneLook` | The bounds of `q_3`, `q_4`, `q_5` are a little wider in Lean: 1.9e-6, 2.7e-12, 5.4e-24. |
| Lemma 2 | Two ends for the search. | A | `late_upper_end`, `late_lower_end_page`, `late_lower_end_late` | `LateEnds` |  |
| Theorems 4, 5 | The search with two ends has `q ≤ 1/4` after a number of looks known beforehand, whatever places are proposed. | A | `late_search_start`, `late_search_late` | `LateSearch` |  |
| "Good proposals", all late | Halley's step for `F` from `q ≤ 1/4` leaves at most `1.72 q ^ 2`. | A, all late; any `F` with a constant `k` | `halley_step` | `LateLastSteps` |  |
| "Good proposals", from the start | Halley's step in the log of the shape from `q ≤ 1/4`, where the size of `b F` is at most 1/2, leaves at most `0.94 q`, and at most `0.6 q` from `q ≤ 1/8`. | A, some from the start | `halley_log_step`, `halley_log_step_near` | `LateLastSteps`, `LateHalleyNumbers` |  |
| "Good proposals", the last steps | From `q ≤ 1/4` places that are Newton's or Halley's, in any order, go to the best shape; `q ≤ 0.94 ^ n / 4` after `n` of them, `q ≤ 0.6 ^ n / 8` after `12 + n`; each says how far off it is. | A | `late_last_steps_start`, `late_last_steps_late` | `LateLastShape` |  |
| The gap of a fit (in the code, not on the page) | No Weibull has a log-likelihood that is more than `r abs(F b) (-log (1 - q)) / k` above that of the shape `b` with its best scale. | A, `q ≤ 1/2` | `late_lost_start`, `late_lost_late` | `LateLastShape` | Without late entry the code takes a smaller number, `stop_bound` in `OneWayWeibull`. |
| Theorem 6 | For a rate `μ k(t) exp (θ g(t))` the best `θ` is the one root of the same equation; when there is one, on which side of 0, how far from 0 at least; one look and Newton's steps hold with `k = R`. | Any measure as the time under watch, with its density `n k`; `g` between `α` and `M`, no closer bounds being possible, and not constant; `r > 0` events | `tilted_best_iff`, `bounded_root_iff`, `bounded_root_place`, `slowBend_bounded` with `SlowBend.look`, `SlowBend.steps` | `TiltedMean`, `OneLook` |  |
| After Theorem 6: the Gompertz | The best shape is where the mean age under watch, weighted by `exp (ν x)`, is the mean age of the failures; there is one unless all failures are at the greatest age; it rises exactly if the plain mean is below. | Data A, on the age itself | `gompertz_best_iff`, `gompertz_best_exists_iff`, `gompertz_rising_iff` | `GompertzRows` |  |
| The same: one peak, not only one best answer; what is lost; none if only a rising hazard is allowed and the mean age under watch is not before the failures' |  | Data A, on the age itself | `gompertz_top_is_best`, `gompertz_lost`, `gompertz_none_rising` | `LateGompertz` |  |
| The same: how it is found | Two ends to begin with, on either side of 0; doubling; the search; Newton's and Halley's last steps. | Data A, on the age itself | `gompertz_first_rising`, `gompertz_first_falling`, `gompertz_doubling`, `gompertz_search`, `gompertz_last_steps` | `LateGompertz`, `LateMeasureSteps` |  |
| After Theorem 6: the processes and the covariate | When there is a best one: Cox and Lewis's, Goel and Okumoto's, Yamada's, the Rayleigh process, an Exponential with one covariate. | One system from 0 to `T`; for any time under watch `any_exists`, `rising_exists`, `falling_exists` | `cox_lewis`, `goel_okumoto`, `yamada`, `rayleigh` with `rayleigh_time`, `one_covariate` | `LateProcesses` | For the covariate the likelihood is taken as in the text, `r log μ + θ (sum of z) - μ (sum of w exp (θ z))`. |
| A Gumbel and a GumbelLEV | The same as a Weibull on the logs: the best answer by its equation, one peak at most, when there is one, what one look says is lost, two ends, the search, the last steps. | Failures at known ages and units still running, each watched from an age of its own or from the start; for a GumbelLEV failures and units found failed, in windows with an end or none. A failure at the end of its window (the start of it for a Gumbel) is allowed | `gumbel_is_score`, `lev_is_gumbel`, `lev_best_iff`, `lev_top_iff`; `gumbel_best_iff`, `gumbel_top_is_best`, `gumbel_exists_start`, `gumbel_exists_late`, `gumbel_look_start`, `gumbel_look_late`; `upper_end`, `lower_end_page`, `root_within_pos`; `search_tail`, `search_within`, `steps_tail`, `steps_within` | `LateGumbel`, `LateUnits`, `LateUnitsEnds`, `LateMeasure`, `LateMeasureSteps`, `LateMeasureExists` | Other rows (ranges, two-sided windows) are not the solved case. |
| Theorem 7 | Zeros split off: the best law is that of the data without them, the best share `z / (z + n_s)`. | `z > 0` zeros and rows of data A above 0, one of them watched from 0; any law, not only a Weibull | `zeros_split`, `zeros_best_iff` | `LateZeros` |  |
| Theorem 8 (a) | With all running units at `T` the likelihood splits, and the best share is `(r / N) / F(T)` or 1. | Failures up to `T`, running units at `T`, all from the start; any law with `F(T) > 0` | `share_split`, `share_best_iff` | `LateShare` |  |
| Theorem 8 (b) | The best law of the failures alone, if it has `F(T) ≥ r / N`, is a best answer. | The same, any set of laws | `share_from_failures` | `LateShare` |  |
| Theorem 8 (c) | If a law expects more failures than there were, the share 1 is not the best with it. | The same | `share_below_one` | `LateShare` |  |
| Theorem 8 (d) | For seven families the plain fit is the best answer exactly if it expects no more. |  |  |  | Not in Lean: it rests on Theorem 5 of `limited_share.rst`. |
| Theorem 9 (a) | At a peak with the share 1 the Weibull is the plain fit. It is a peak if its `F(T)` is below `r / N`, and none if above. | The data of Theorem 8, a Weibull | `share_one_is_plain`, `plain_is_top`, `plain_is_no_top`, `plain_likelihood`; its `F(T)`: `plain_chance` | `LateShareWeibull` |  |
| Theorem 9 (b) | With `r / N ≥ 0.9502` there is one peak. |  |  |  | Not in Lean: it rests on Theorem 9 of `counting_peaks.rst`. |

### weibull_direct_regressions

What was tried and found: [`notes/weibull_direct_regressions.md`](notes/weibull_direct_regressions.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The slopes of `q` are `-ε`, `ε (z + ε - 1) > 0`, and a third one between `-z` and 1 times the second. |  | `weibull_regression_third_slope` | `WeibullRegressionsTerms.lean` |  |
| Lemma 2 | The second slope of a unit that failed between two ages has the three parts of the page, none below 0; it is 0 only where neither log hazard moves; `w` is concave. |  | `weibull_regression_between_slopes` | `WeibullRegressionsTerms.lean` |  |
| Theorem 1 | Minus the log-likelihood is convex; strictly, with one best answer at most, if the rows determine the unknowns; and if not there is no best answer or there are infinitely many. | Any rows, weights, no window; `WeibullPH` and `WeibullAFT` | `weibull_regression_convex`, `weibull_aft_none_or_many` | `WeibullRegressionsRows.lean` |  |
| Newton's steps | The slope and second slopes that the steps are made of are those of minus the log-likelihood; the halving ends. | The same | `weibull_regression_steps_slopes`, `Bowl.Good.bowl_halving_ends` | `WeibullRegressionsRows.lean`, `WeibullRegressionsBowl.lean` |  |
| Theorem 2 | From any start with a shape above 0 the steps go to the best answer; from some step on the whole step is taken, and each distance is at most a constant times the square of the one before. | The same, rows that determine the unknowns, a best answer, a failure at a known age or between two ages above 0 | `weibull_regression_newton`, `weibull_aft_newton` | `WeibullRegressionsRows.lean` |  |
| Theorem 3, step (1) | No part of `H̄` falls faster than `e^(-Λ t)`. | The same rows | `Units.slow` | `WeibullRegressionsUnits.lean` |  |
| Theorem 3 | One look: there is exactly one best answer, the log-likelihood is short of it by at most the number of the page, and each unknown is within `t*` times the root of its entry in the diagonal of `H̄⁻¹`. | The same rows, a positive definite `H̄`, `u ≤ 1/2`, `t* ≤ T` | `weibull_regression_look`, `weibull_aft_look` | `WeibullRegressionsRows.lean` |  |
| Theorem 3, the series | The number is `λ̄² (1/2 + u/6 + u²/12 + ...)`, with the coefficient `1 / ((k + 1) (k + 2))` of `u^k`. |  | `Bowl.offBy_series` | `WeibullRegressionsLook.lean` |  |

<!-- The tables of the notes end here -->

## The files

- `SurpyvalProofs/GeneralBest.lean`, `GeneralDescent.lean`, `GeneralLogConcave.lean`: the steps that most pages take, for any
  function: concavity from the second slopes, that there is a best answer and one at most, a parameter and its log; steps that
  arrive (Newton's with halving, and from one side); and that the logs of all the chances that rows have are concave if the
  density is log-concave, with the Normal, the smallest extreme value, the Logistic and the log of a Gamma as such laws. No
  theorem of a page is in them.
- `SurpyvalProofs/Definitions.lean`: the data, the Weibull and its log-likelihood as in SurPyval, and what a peak and a best
  answer are. All theorems on the Weibull use it, so it is the part to compare with the package.
- `SurpyvalProofs/Row.lean`, `row_concave`: one unit whose age is known to be in a range, seen only because it is in a
  window. The log of that chance is concave in the rate. With `u = x^beta` and the rate `alpha^(-beta)` this is a Weibull at a
  held shape. It is one row, and the range and the window both have an end. Concave does not say that there is a highest
  point: the log can be level, or rise all the way to the rate 0.
- `SurpyvalProofs/Rate.lean`: a Weibull at a held shape, for every kind of row in every window. What a row adds to the
  log-likelihood is concave in the rate `alpha^(-beta)` (`row_concave_rate`), and so is the sample's (`sample_concave_rate`). It is
  strictly concave with one failure at a known age, or one range narrower than its window, but for a unit still running in a
  window without an end, which adds a straight line (`sample_strict_rate`). If some row says something, the log-likelihood
  rises strictly up to one best rate and falls strictly from there on, or it is strictly monotone (`rate_shape`). It does not
  say which, nor anything on two shapes.
- `SurpyvalProofs/Ridge.lean`: Theorem 1 (a) and (b) of `counting_peaks.rst`, for any function of two numbers. Where the
  second number has at most one best value at each value of the first, the peaks are one to one with those of the curve of
  the best values (`isPeak_iff`, `peaks_bijOn`; `isTop_iff` for tops).
- `SurpyvalProofs/Strip.lean`: a point higher than all of two lines, and between them, gives a peak between them
  (`Concave2.exists_peak`), for a function that is analytic and strictly concave in the second number with a highest value in it.
- `SurpyvalProofs/Between.lean`: the same for the log-likelihood of a Weibull, on data in which every shape has a best scale
  (`exists_peak_between`).
- `SurpyvalProofs/OneCurve.lean`, `peaks_of_curve`: **the peaks of a Weibull are those of one curve.** Take the highest
  log-likelihood that each shape can have, over all scales. That is a curve in the shape alone. For any data that make sense and say
  something, with any censoring and any windows, the peaks of the likelihood in scale and shape are one to one with the peaks of
  that curve, each at its shape. So a search along the shape alone misses no peak and finds none that is not there. The curve
  is looked at where a best scale exists. A peak of it need not be the best answer: the likelihood can be higher still towards
  an edge, where it is not reached.
- `SurpyvalProofs/ManyPeaks.lean`, `many_peaks`: Theorem 8 of `counting_peaks.rst` for the Weibull. For every `K` there are data,
  whole numbers of units found failed and units still running, on which the likelihood has at least `K` peaks: `K` different
  points, each higher than every other point near it.
- `SurpyvalProofs/ThreePeaks.lean`, `three_peaks`: Theorem 7 of `counting_peaks.rst`. On the 200 units of its table the likelihood
  of a Weibull has at least three peaks, with shapes between 1/20 and 2/5, between 2/5 and 2, and between 2 and 8. The numbers are
  enclosed by interval arithmetic that Lean checks (`dyadic_interval`), so nothing rests on a program outside it. That there are
  no more than three is `CountOf200.lean`.
- `SurpyvalProofs/Ceiling.lean`: first forms of Theorems 10a and 10b of `counting_peaks.rst`, those that the 200 units need: `line_ceiling` with
  `max(K, 0)`, `gain_ceiling` for `f < 1`, the two together (`strip_ceiling`), and strips that follow each other (`strips_cover`: up to the last
  end, and without it).
- `SurpyvalProofs/CeilingParts.lean`: the forms that SurPyval uses, for any functions with the derivatives they name: the rise on either
  side of the middle for a second derivative of either sign (`side_ceiling`), what a better rate adds for any `f > 0` (`gain_any`), or where the
  slope is not above 0 (`gain_falling`). And which way the functions of a hazard go (`etaOf_anti`, `chiOf_mono`, `chiSq_anti`).
- `SurpyvalProofs/CeilingRows.lean`, `ceiling_over_strip`: **Theorems 10a and 10b for rows of every kind in every window.** The page's formulas for
  each row, and that they are the slopes they are said to be. The last section bounds their parts over a strip from its ends or its middle.
  `ceiling_from_rates` is the same from bounds at any rates.
- `SurpyvalProofs/CeilingNumbers.lean`: Theorem 11 (a) as SurPyval uses it (`ceiling_small_shapes`), and the inequalities that its numbers rest on. That
  the rows have limits at the shape 0, which the page says besides, is not here.
- `SurpyvalProofs/CeilingEnds.lean`: Theorem 11 (b) (`ceiling_from_worse_rows`) and (c) (`ceiling_large_shapes`).
- `SurpyvalProofs/MovedLaw.lean`, `MovedCumulants.lean`: **the part "Bounds over the piece" of Theorem 13**, for any law and any two variables with the mean 0. An integral of what is not below 0 is at most the
  highest of those at the four corners of a box (`mo_le_corner`), and from these come bounds of all third cumulants in the box (`Box.third`).
- `SurpyvalProofs/StripCeiling.lean`, `moments_ceiling`: Theorem 13 for a sum of logs of such integrals, with weights of either sign.
- `SurpyvalProofs/NormalStrip.lean`, `normal_ceiling_over_strip`: **Theorem 13 for a normal law with one mean**, for the likelihood of `NormalRegression.lean`, with rows that share a window put together
  (`Merged`), and the strip that starts at `1 / sigma^2 = 0`, which Theorem 15 (a) needs.
- `SurpyvalProofs/NormalEnds.lean`: **Theorem 14**, the small spreads: (a) `normal_ceiling_from_worse_rows`, (b) `normal_ceiling_small_spreads`. The second half of each is the mirror image of the first (`LineRow.flip`).
- `SurpyvalProofs/NormalLevel.lean`: **Theorem 15**, the large spreads. (b) is `normal_ceiling_large_spreads`. (a) is `normal_drop` (rows without a known age may be left out) and then
  `normal_ceiling_over_strip` on a strip that starts at 0.
- `SurpyvalProofs/GompertzStrip.lean`: **the ceiling for a Gompertz**: `gompLogLik`, its likelihood for rows of every kind in every window; Theorems 10a and 10b (`gompertz_ceiling_over_strip`), with the bounds of their parts over a strip
  (`ageTilt_mono`, `ageSpread_anti`, `log_age_from_middle`), and Theorem 12 (`gompertz_ceiling_steep_down`).
- `SurpyvalProofs/LogisticPath.lean`, `LogisticEntry.lean`: **Theorem 7a of `truncated.rst`.** With the log of the chance to have failed by the entry as the second number, the likelihood makes sense for every such number, and not only below 0. So the path is there at every
  spread, and its curve is concave all along (`Sample.path_falls`). The mirror image (units found failed, seen up to the same age) and Theorem 7b are not in Lean.
- `SurpyvalProofs/OneNumber.lean`: **Theorem 19 of `counting_peaks.rst`**, for a Weibull with any shape that is held, and so for the Exponential and the Rayleigh.
- `SurpyvalProofs/UnitsStrip.lean`, `units_strip`: such a strip for the 200 units, with the numbers it asks for.
- `SurpyvalProofs/SmallShapes.lean`: **Theorem 17 of `counting_peaks.rst`**, for any rows: each row gets one number from `B` (`Row.smallCost`), and if they add up to less than 0 the two slopes are 0 together at no shape up to `B` (`no_flat_small`). There is such a `B` if and only if some row is of the
  page's kind (5) (`small_end_iff`). The page's `z < 2` is not needed.
- `SurpyvalProofs/LargeShapes.lean`: **Theorem 16 of `counting_peaks.rst`**, for any rows: its hypothesis at `B` (`SteepEnough`, with (a) and (b)) leaves no shape from `B` on at which the two slopes are 0 together (`no_flat_large`), and it holds at every shape from some shape on if some row is not explained by
  the age `P` (`steep_in_the_end`; in one sentence `large_end_there`).
- `SurpyvalProofs/CurvePeaks.lean`: **Theorem 18 (c) of `counting_peaks.rst`**, for any rows. `CurvedStrip` is the page's third kind of strip, with the curve itself in the place of the ranges of (b): the slope of the curve moves by `curveBend`, the page's `Q - C^2 / l_cc` (`curve_slopes`). The page's first two kinds are one here:
  no point has both slopes 0. (a), (b) and (d) are in `StripKinds.lean`.
- `SurpyvalProofs/StripKinds.lean`: **Theorem 18 (a), (b) and (d) of `counting_peaks.rst`**, for any rows. `StripData` is what (a) and (b) ask for, `InSlopes` and `InBends` the two ranges of (b), and `FirstKind`, `SecondKind` and `ThirdKind` the kinds of (c). (d) is `first_by_start` and `first_by_rate`; its second half needs no
  condition on the windows. `peaks_counted_page` is the whole count: Theorems 16, 17 and 18 in one.
- `SurpyvalProofs/UnitsCount.lean`, `UnitsFar.lean`, `CountTactics.lean`, `CountStripsA.lean` to `CountStripsD.lean`, `CountOf200.lean`: **the 200 units have exactly three peaks** (`exactly_three`). At a peak both slopes are 0. By hand, there is none for a
  shape up to 1/100 (`small_end`) or from 5.5 on (`steep_end`). Some 140 strips do the rest. On each the best rate is shut in a band about a line, and there either the slope along the line is not 0 (`no_flat`), or the likelihood bends up along it (`no_top`), or it is strictly concave in
  the shape and the log of the rate together, so that there is one such point at most (`one_flat`). That is Theorem 18 (c) with the band in the place of the curve. Nothing rests on a program: Lean checks every number. It takes six minutes with two processes, so `lake build` leaves the last six files out:
  `lake build SurpyvalProofs.CountOf200` checks them.
- `SurpyvalProofs/BestOf200.lean`, `best_of_200`: **the best answer of the 200 units is proven, not only found.** The shapes up to 1/40 and
  from 3 are done by hand, and 61 strips do the rest but for 0.89 to 0.92. No program is believed. It takes two minutes and 5 GB, so
  `lake build` leaves it out: `lake build SurpyvalProofs.BestOf200` checks it. For other data the theorems are
  there (`CeilingRows.lean`, `CeilingEnds.lean`), but no program yet that writes such a file from rows.
- `SurpyvalProofs/NoWindows.lean`: a Weibull without truncation, any mix of failures, running units, units found failed and
  ranges. If a failure has a known age, or there are two different ages at which anything is known, two tops are the same point
  (`one_top_no_windows`), and a top is higher than every other Weibull (`top_is_best_no_windows`). It does not say that there is
  a top. Without the condition there can be a whole curve of best answers (`two_tops_at_one_age`).
- `SurpyvalProofs/LateEntry.lean`: a Weibull, failures at known ages and units still running, each under watch from an age of its
  own, and at least one failure. Two tops are the same point (`one_top_followed`), and a top is higher than every other Weibull
  (`top_is_best_followed`). If every unit came late, there is a best answer exactly if the mean log age of the failures is later
  than the middle of the time watched and no one age explains every row (`best_iff_late`); if some unit was watched from the
  start, exactly if no one age explains every row (`best_iff_from_start`).
- `SurpyvalProofs/Existence.lean`: when a Weibull without truncation has a best answer. If a failure has a known age, or a range
  starts after the age 0, exactly if no one age explains every row (`best_iff_no_windows`). If every unit was only found failed
  or still running, there is a single best answer exactly if, besides, the units found failed have the higher mean log age
  (`best_iff_only_censored`).
- `SurpyvalProofs/RidgeConcave.lean`: Theorem 1 (a) and (b) of `ph_one_curve.rst`. As `Ridge.lean`, but the second number is any
  number of numbers, and the function is strictly concave in them (`isPeak_iff_highCurve`, `peaks_bijOn_highCurve`).
- `SurpyvalProofs/LogRate.lean`, `row_log_rate`: a row in a window without an end is concave in the log of its rate, and strictly
  if it says something.
- `SurpyvalProofs/Covariates.lean`: rows with covariates and the log-likelihood of `WeibullPH`, to compare with the package.
- `SurpyvalProofs/OneCurvePH.lean`, `ph_peaks_of_curve`: **the peaks of a Weibull regression are those of one curve,** for any number
  of covariates. Take the highest log-likelihood that each shape can have, over all scales and coefficients. The peaks in scale, shape
  and coefficients are one to one with the peaks of that curve. It holds for failures, running units, units found failed and
  ranges, with late entry or without. The covariates have to have full rank. With right truncation the
  proof does not carry over: a shape can have two best answers (`TwoBest.lean`).
  It does not say how many peaks there are, nor that a peak is the best answer.
- `SurpyvalProofs/Separation.lean`: when such a regression has a best scale with best coefficients at a shape. Exactly if the
  covariates do not separate the rows (`best_iff_notSeparated`), and the shape is not in that condition. So there is a best at
  every shape (`best_at_every_shape`), or at none, and then the likelihood has no top at all (`no_top_if_separated`).
- `SurpyvalProofs/Stretch.lean`: how the log of the chance to fail in a stretch bends in the log of the rate. These are two of the three
  parts of Lemma 1 of `ph_one_curve.rst`; the third, `G > 0`, is not needed.
- `SurpyvalProofs/MiddleRule.lean`: Theorem 3 of that page. A row in a window that ends is concave in the log of its rate exactly
  if it has the middle rule (`concave_iff_middleRule`), and then strictly, if it says something (`strict_of_middleRule`).
- `SurpyvalProofs/OneCurveBelow.lean`: Corollary 1 of that page, a Weibull regression with right truncation
  (`ph_peaks_of_curve_below`, `best_iff_middleRule`, `middleRule_shapes`).
- `SurpyvalProofs/OnePeakPH.lean`: Weibull regressions with one peak at most, for any number of covariates of full rank. The data are
  failures at known ages and units still running, with late entry (`ph_one_top_followed`), or rows of any kind without windows,
  with ages and covariates that tell the shape and the coefficients apart (`ph_one_top_no_windows`). A top is higher than every other
  regression, and so is a point at which all slopes are 0 (`ph_top_is_best_followed`, `ph_flat_is_best_followed`, and the same
  with `no_windows`). It does not say that there is one. For one sample, without covariates, the last is
  `flat_is_best_followed` and `flat_is_best_no_windows`.
- `SurpyvalProofs/ExistencePH.lean`: when a Weibull regression without truncation has a best answer. The covariates have full rank, and
  some failure has a known age or some range starts after the age 0. There is a best answer exactly if no rule, an age for each unit
  whose log is linear in its covariates, explains every row, and the covariates do not separate the rows, as in `Separation.lean`
  (`ph_best_iff_no_windows`). There is only one (`ph_one_best_no_windows`).
- `SurpyvalProofs/LateEntryPH.lean`: when a Weibull regression on failures and running units with late entry has a best answer. The
  covariates have full rank. If some unit was watched from the start, the two conditions of `ExistencePH.lean` decide
  (`ph_best_iff_from_start`). If every unit came late, the likelihood also has to rise from the best law whose hazard is constant in
  the log of the age (`ph_best_iff_late`). Those laws are the limit as the shape goes to 0 (`edge_is_limit`, `edgeSlope_is_slope`).
- `SurpyvalProofs/OneLookPH.lean`: when a Weibull regression has a best answer on units that were each only found failed or still
  running, without truncation. Besides the two conditions of `ExistencePH.lean`, the likelihood has to rise from the best flat law, in
  which a unit had failed when it was looked at with a chance that its covariates decide and its age does not
  (`ph_best_iff_only_censored`). Those laws are the limit as the shape goes to 0 (`flat_is_limit`, `flatSlope_is_slope`).
- `SurpyvalProofs/NormalStretch.lean`: the normal law cut to a stretch: its variance is above 0 (`spread_pos`) and grows with the
  stretch (`spread_lt`).
- `SurpyvalProofs/NormalRegression.lean`: Theorem 7 of `ph_one_curve.rst` with Theorem 1 (b). The rows on the line and the log-likelihood
  of a regression of the normal law, to compare with the package (`LineRow`, `lineLik`, and `lognormalLik` for rows of ages);
  `normal_peaks_of_curve` and `lognormal_peaks_of_curve`. The coefficients of `LogNormalAFT` are
  those of `lognormalLik` with the other sign.
- `SurpyvalProofs/NormalSeparation.lean`: the second half of Theorem 7, when there is a best answer at a spread (`normal_best_iff`,
  `lognormal_best_iff`).
- `SurpyvalProofs/TwoBest.lean`, `two_best_at_one_shape`: Theorem 5a of `ph_one_curve.rst`. The numbers are enclosed by interval
  arithmetic that Lean checks.
- `SurpyvalProofs/LateEntryAny.lean`: a Weibull regression on rows of any kind, with late entry and without right truncation. One unit that was
  watched from the start and failed at a known age is enough for the two conditions of `ExistencePH.lean` to decide
  (`ph_best_iff_one_from_start`). If every unit came late, the likelihood has to be as high somewhere as at the best law whose hazard is
  constant in the log of the age (`ph_best_iff_reaches_edge`), and it is if it rises from there (`ph_best_of_rises`). Those laws and that rise are the
  limits as the shape goes to 0 (`edgeAny_is_limit`, `slopeAny_is_slope`). It does not say how many peaks there are.
- `SurpyvalProofs/RareFailures.lean`, `rate_attained`: one group at a held shape, in any windows. As the rate goes to 0 failures become rare, and a unit that is
  known of only because it failed by some age keeps its likelihood. The theorem says when that limit is the highest, so that no rate is best.
- `SurpyvalProofs/Groups.lean`: Theorem 17 and Corollaries 6 and 8 of `truncated_regressions.rst` for `WeibullPH`, and the first half of its Theorem 6 (a) with windows that end.
  *Name groups* (`NamesGroups`) means that any number for each value of the covariates is a constant plus a mix of them. The usual coding, with a covariate that is
  0 or 1 for each group but the first, does that (`namesGroups_of_dummies`). `shapeBest` is the least upper bound over all scales and coefficients, and that is the
  page's `p(b)`, a sum over the groups (`shapeBest_groups`).
- `SurpyvalProofs/LimitRows.lean`: what one row adds in the limit, along each of the three ways.
- `SurpyvalProofs/EveryLimit.lean`: **every limit of the likelihood of a Weibull regression**, Theorem 18 of `truncated_regressions.rst`, with its Lemma 20 (`way_behind`), and from it Theorems 14
  and 16, the first part of Corollary 9, and Corollary 11 (a). `atRow r k` is the page's `x' k`. The three ways are `IsRareWay`, `IsFlatWay` and `IsSteepWay`, and their limits `rareLimit`,
  `flatLimit` and `steepLimit`. For one sample, without covariates, the regression has none (`p = 0`).
- `SurpyvalProofs/NormalHazard.lean`: the hazard of the normal law. It rises at a rate between 0 and 1, its log is concave, and it is convex
  (Sampford's inequality); and what it is far out.
- `SurpyvalProofs/LateNormal.lean`: Theorem 7 of `truncated.rst` for the LogNormal, with Corollary 2, on the rows of `LateEntry.lean`
  (`lognormal_best_iff_late`, `lognormal_best_iff_from_start`).
- `SurpyvalProofs/CompleteWeibull.lean`: a Weibull on complete data, solved by steps that need no check. `u` is the log of the age less its mean, and
  `P(b) = ∑ n e^(b u) (b u - 1)`. The arithmetic of a computer is not in it.
- `SurpyvalProofs/OneWayWeibull.lean`: Theorems 1 to 4 of `weibull_one_way.rst`, the same with units still running. `oneWayStep` is the step in
  `surpyval/univariate/parametric/fitters/one_way.py`. How many steps it takes, that they are quadratic in the end, and the arithmetic of a computer are not in it.
- `SurpyvalProofs/GuardedShape.lean`: Theorem 7 of `weibull_direct_looks.rst`, with Lemma 1 (c). Lemma 1 (b) is `look_error` in `OneWayWeibull.lean`. `Look.next` is one look. Nothing is
  asked of the factor, so it can be Newton's or Halley's.
- `SurpyvalProofs/ProductShape.lean`: Theorem 6 of that page, and the last sentence of Theorem 7. The proof is another than the page's: it stays with real numbers, bounds the slopes of `log (b U(b))` by four moments, and
  gives smaller constants. The page's Theorems 1 to 5 are not in Lean, nor the arithmetic of a computer.
- `SurpyvalProofs/OneLook.lean`: Theorems 2 and 3 of `weibull_direct_late.rst`, for any rising function whose curvature is at most `k` times its slope (`SlowBend`).
- `SurpyvalProofs/TiltedMean.lean`: the mean of a variable under weights `e^(b X)`, for any measure. Lemma 1 of that page (`third_bounded`, `third_tail`) and Theorem 6.
- `SurpyvalProofs/GompertzRows.lean`: Theorem 6 for the rows of a Gompertz, with SurPyval's `Hf`, `sf` and `df`.
- `SurpyvalProofs/SharedShape.lean`: the model of Kundu, Mitra and Ganguly (arXiv 2008.07966), whose Theorem 1 has one best answer under a condition on the data, which can never hold when
  every unit entered late. For one peak none is needed, and exactly when there is a best answer is `best_iff_from_start` and `best_iff_late` in `LateEntry.lean`: with all units late there can be none.
- `SurpyvalProofs/LateLook.lean`: Theorem 1 (a) and (b) of that page, and Theorems 2 and 3 for its rows. Theorem 1 (c) is `best_iff_from_start` and `best_iff_late` in `LateEntry.lean`. Theorems 7 to 9 are not in Lean.
- `SurpyvalProofs/LateSearch.lean`: Theorems 4 and 5 of that page (Theorem 4 is `J = 0`). `Hunt.next` is one look, as the page has the rule.
- `SurpyvalProofs/LateEnds.lean`: Lemma 2 of that page. With it the whole rule of the search is covered, from the first two ends to the last step, but for the arithmetic of a computer.
- `SurpyvalProofs/OneWayNumbers.lean`: Lemma 1 of that page, four inequalities in one number and what they give for every `kappa` (`bendOf_ge`, `bendOf_low`).
- `SurpyvalProofs/Plotting.lean`: Theorems 1 and 2 of `other_measures.rst`. `x` is the age, `X` the age or its log, `Y` the position on the scale of the family.
- `SurpyvalProofs/PlotPivot.lean`: the first half of Theorem 27 of that page, and Theorem 28.
- `SurpyvalProofs/ThreeAges.lean`: Theorem 30 of that page. `ageRatio` is its `ρ(γ)` and `meanRatio` its `ρ*`.

As a check of the definitions, and no part of a proof, the conditions were worked out in Python and compared with what SurPyval's `fit`
does. It refused exactly the data that have no best answer by these theorems, on 300 random samples for `LateEntry.lean`, 300 for `LateNormal.lean`, 400 for
`Existence.lean`, and with one covariate 387 for `ExistencePH.lean`, 393 for `LateEntryPH.lean`
and 391 for `OneLookPH.lean`. The log-likelihoods of
`NormalRegression.lean` agree with SurPyval's on 225 fits to 1.1e-15.

Lean 4.37.1 prints for each of these theorems `depends on axioms: [propext, Classical.choice, Quot.sound]`, the three that all of
Mathlib rests on.

With Lean installed, `lake exe cache get` and `lake build` check them, all but `BestOf200.lean` and `CountOf200.lean` with its strips. `#print axioms` at the end of a file must not
name `sorryAx`, which would stand for a step left out.
