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
| **Which truncated data have a best answer.** Comparisons of the ages say that there is one, or that there is none; for all other data there is one exactly if some Weibull is at least as likely as a number that is worked out from the rows. | Any rows, any truncation; some row says something | `truncated_weibull` | `TruncatedWeibull.lean` |
| That number is the least that Weibulls near no Weibull at all end below, and some come as near to it as one likes. | The same | `ends_at_most_number`, `ends_at_number` | `TruncatedBest.lean` |
| A Weibull at least as likely as the number proves that there is a best answer. | Any rows, any truncation | `best_of_reaches` | `TruncatedBest.lean` |
| Four things that can be read off the rows are enough for a best answer; they hold exactly if the number is minus infinity. | Any rows, any truncation | `best_of_four`, `number_bot_iff` | `TruncatedBest.lean` |
| There is none if one age explains every row (with a failure at a known age, or some room about the age); if the ranges only touch at one age, in windows that nest; or if a law spread ever wider explains every row. | Any rows, any truncation; some row says something | `none_at_one_age`, `none_if_touch`, `none_if_spread_out` | `TruncatedBest.lean`, `TruncatedTouch.lean` |
| **A Weibull fitted by product of spacings** (`how="MPS"`). The product is the likelihood of made-up rows. | Any rows, any truncation | `spacings_is_likelihood` | `MeasureSpacings.lean` |
| There is one best answer, and no other peak, exactly if no one age explains every row. | Any rows, no truncation; failures at two ages or a tie, or a range that starts after age 0 | `spacings_best_iff`, `spacings_only_peak` | `MeasureSpacingsBest.lean`, `MeasureSpacingsClimb.lean` |
| The same, if besides the units found failed have the higher mean log age, the one failure counted on both sides. | One failure at a known age or none, and units found failed and still running, no truncation | `spacings_one_failure_iff`, `spacings_one_failure_exists_iff` | `MeasureSpacingsOne.lean` |
| A climb with halved steps reaches it from any start; with one failure at a known age or none, and otherwise units found failed and still running, from any start better than every flat law. Four slopes say how far off a fit can still be, where they are small enough. | Any rows, no truncation | `spacings_climb`, `spacings_climb_on_line`, `spacings_climb_one_failure`, `spacings_gap` | `MeasureSpacingsClimb.lean` |
| **With an offset, by product of spacings:** none if the first failure is tied with nothing known to have failed before it; else one exactly if some Weibull is as good as the best Gumbel. | Any rows, no truncation; some unit known to have failed between two ages later than the first by which one had | `offset_spacings_none`, `offset_spacings_best_iff` | `MeasureOffsetSpacings.lean` |
| Where no unit did, for some data: with one failure at each of two ages the offsets are equally good; a farther one is always better; or a nearer one is. | Only the rows that the theorems list | `offset_spacings_two_failures`, `offset_spacings_farther`, `offset_spacings_nearer` | `MeasureOffsetFew.lean` |
| How much better than the fit any other offset, scale and shape can be: the highest of the numbers of the pieces. | As two rows above | `offset_spacings_best_by_pieces` | `MeasureOffsetPieces.lean` |
| **The same where units were seen through windows:** the product is the likelihood of made-up rows, so the cells that settle the best likelihood with a shape of 1 or more settle the product. | Any rows, any truncation | `windowSpacings_is_likelihood`, `keptRows_within`, `program_ceiling` | `MeasureOffsetWindowSpacings.lean`, `MeasureOffsetWindowKept.lean` |
| There is none if two units or more failed at the first age at which, or by which, one is known to have failed. | The same | `windowSpacings_no_limit`, `windowSpacings_no_best` | `MeasureOffsetWindowSpacings.lean` |
| **By moments** (`how="MOM"`): exactly one Weibull has the mean and the variance of the ages if they are not all the same, and none if they are. | Failures at known ages | `moments_fit_iff` | `MeasureMoments.lean` |
| **The same with truncation**, one window for all or one for each unit: some Weibull has the mean and the spread of the ages given their windows if one of them failed neither at the last age nor at the end of its window, and they are spread less than the power law with their mean, where there is one (its spread can be infinite); if the windows have an order, only then, and there is only one. | Failures at known ages, late entry and an end | `solves_if`, `answer`, `one_answer` | `MeasureWindowMomentsAnswer.lean`, `MeasureWindowMoments.lean` |
| For an Exponential and a Rayleigh there is just one if some window has no end, or if the power law of its shape has a mean above that of the ages, and else none. | The same | `shape_held` | `MeasureWindowMoments.lean` |
| **With an offset, by moments, no truncation:** exactly one Weibull with an offset has the mean, the variance and the skewness of the ages if their skewness is above about -1.1395, that of a Gumbel, and none otherwise. It can start at the first failure or after it, and then no fit has the moments. For a Gamma and a LogNormal the same with 0 in place of -1.1395, and an Exponential and a Rayleigh always have exactly one with the mean and the variance. | Failures at known ages, not all the same | `weibull_of_ages`, `weibull_before_first`, `gamma_of_ages`, `logNormal_of_ages`, `exponential_before_first`, `rayleigh_before_first`; the number `logSkew_number`, `logSkew_near` | `MeasureMomentsOffset.lean`, `MeasureMomentsOffsetGumbel.lean`, `MeasureMomentsOffsetOthers.lean` |
| **With an offset, by moments, one window for all:** an answer with a shape above 1 is the only one, and so is one with the shape 1 that starts after the window does. If one has the shape 1 and starts no later than the window, every offset that does is as good. If all have shapes below 1, one at most starts no later than the window, and, if the window has no end, one at most later. | Failures at known ages, one window for all units | `high_shape_only`, `exponential_answers`, `low_shapes_two`; two Weibulls `both_before`, `both_below_one`, `earlier_before_window` | `MeasureOffsetMomentsWindow.lean` |
| **The same with one late entry and no end:** the standard deviation of the time since the entry over its mean, and the skewness, say whether a Weibull that starts before the entry has the mean, the spread and the skewness of the ages, and whether one that starts there or later has; there is one at most of each, but for the Exponentials. | Failures at known ages, one late entry for all units | `entry_low`, `entry_high`, `entry_one`, `entry_after`; of the answers `low_answers`, `high_answers` | `MeasureOffsetMomentsEntry.lean` |
| **With an offset, by moments, one window for all, how many:** one answer at most starts no earlier than the window does; and there are two at most in all, one that starts before the window and one that does not, both with shapes below 1, unless one has the shape 1 and starts no later than the window. | Failures at known ages, one window for all units, with or without an end | `one_from_start`, `one_each_side`, `two_at_most`; the order of the variance and of the skewness along the offsets `var_order_from_start`, `cube_order_from_start`, `cube_order_before`, `cube_order_after` | `MeasureOffsetMomentsFromStart.lean`, `MeasureOffsetMomentsCubes.lean` |
| **The same with one window that has an end, when there is none:** how wide the ages can be spread for their mean, and how far they can be skewed to either side for their mean and spread; and if they are spread less than an Exponential with their mean in the window there is one answer at most. It does not say that there is one if these numbers allow it. | Failures at known ages, one window with an end for all units | `none_too_wide`, `none_below_gumbel`, `none_below_start`, `none_over_bounds`, `one_if_narrow`, `none_before_start`, `none_from_start`; by `spread_from_start`, `spread_and_tilt`, `spread_most`, `cube_order_gumbel`, `skew_below_rising`, `skew_below_power` | `MeasureOffsetMomentsNone.lean`, `MeasureOffsetMomentsSpreads.lean`, `MeasureOffsetMomentsCubes.lean`, `MeasureOffsetMomentsBounds.lean` |
| **The same with windows of their own**, if they have an order: with each offset goes one Weibull at most with the mean and the spread, the answers are where its skewness is that of the ages too, and between two offsets with the skewness on either side there is one. It does not say how many there are. | Failures at known ages, late entry and an end | `one_at_offset`, `answer_by_third`, `near_offsets`, `answer_between`, `one_way_before`, `exponential_offsets` | `MeasureOffsetMomentsAlong.lean` |
| Five steps find its shape to within `1e-16` of itself, but for rounding. | The same | `five_steps_sample` | `MeasureFiveSteps.lean` |
| **By least squares** (`how="MSE"`): there is a best answer exactly if the plotted chances are not all the same and, where the first of them are 0, some Weibull is no worse than the step at the first age with a chance above 0. | Any plotted points at two ages or more | `weibull_least_iff`, `weibull_least_iff_step` | `MeasureSquares.lean` |
| There is one if the first age is a failure's and a later one is too. | Failures and units still running, late entry or not, with Fleming and Harrington's chances | `watched_least_of_first` | `MeasureSquaresData.lean` |
| If every rectangle of a cover is settled for a number, no Weibull has a smaller sum of squares than it. | The plotted points | `weibull_fit_by_cells` | `MeasureSquaresCells.lean` |
| **With an offset, by least squares:** if every cell of a cover of the offsets, scales and shapes is settled for a number, no Weibull with an offset has a smaller sum of squares than it; and by the cells at the sides there is a best one, or there is none and the sum falls towards a Gumbel or as the offset closes on the first age by which one is known to have failed. | Any plotted points, without windows | `settled_for_the_data`, `settled_by_numbers`; `offset_fit_by_cells`, `offset_best_by_cells`, `offset_none_by_cells` | `MeasureOffsetSquaresBest.lean` |
| **The same where units were seen through windows**, for nine families: there is a best answer exactly if some member is no worse than every law that the members come as near to as one likes, and which laws those are. | Any plotted points, each with a window of its own | Weibull `window_least_iff_no_worse`, `closure_members`; `gumbel_least_iff`, `lev_least_iff`, `exponential_least_iff`, `rayleigh_least_iff`, `normal_least_iff`, `logistic_least_iff`, `logNormal_least_iff`, `logLogistic_least_iff`; where a point has neither a start nor an end `normal_least_iff'` and the others with a prime | `MeasureWindowSquares.lean`, `MeasureWindowGumbel.lean`, `MeasureWindowOne.lean`, `MeasureWindowNormal.lean`, `MeasureWindowLogistic.lean`, `MeasureWindowFree.lean` |
| If every rectangle of a cover is settled for a number, no member has a smaller sum of squares than it; and when a fit in the part left out is the best. | The same points, for the Weibull, Gumbel, GumbelLEV, Exponential and Rayleigh | `fit_by_cells`, `best_by_cells`, `best_by_cells_to_limits`, `line_best_by_pieces` | `MeasureWindowCells.lean`, `MeasureWindowEdges.lean`, `MeasureWindowGumbel.lean`, `MeasureWindowOne.lean` |
| **With an offset and through windows, by least squares:** what a finished cover of the offsets, scales and shapes says, where a cell can be put by, cut, or give way to a face along which the sum falls: no Weibull with an offset is below the best law met by more than the gap that is stated; there is a best one; or there is none and every one has a better one. | Any plotted points, each with a window of its own | `window_fit_by_cells`, `window_best_by_cells`, `window_best_near_E`, `window_none_by_cells`; by the numbers of the cells `seen_settled_by_numbers`, `seen_best_by_numbers`, `seen_none_by_numbers` | `MeasureOffsetWindowSquaresFit.lean`, `MeasureOffsetWindowSquaresJoined.lean` |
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
| **Two peaks that are exactly equally high, and both the best**: one group watched from the start and looked at once, at `y`; one that came late, at `l`, and was looked at once, at `x`. With `y > x` there are exactly two, exactly equal, if `k`, the log of the first group's share still running over that of the second's, is above `K = (1 + r)^(1 + 1/r) / r`, with `r = log(x / l) / log(y / x)`. | Units found failed and units still running, in two such groups | `two_equal_peaks`, `two_peaks_iff`; an example `the_example` | `TwoGroups.lean` |
| Otherwise one, and it is the only best answer: at the shape `log(1 + r) / log(x / l)` for `y > x` and `k ≤ K`; for `y < x`; and for `y = x` with `k > 1`. With `y = x` and `k ≤ 1` there is neither a peak nor a best answer. | The same | `one_peak_at_turn`, `one_peak_sooner`, `one_peak_same_age`, `no_best_same_age` | `TwoGroups.lean` |
| If the second group is known only because it had failed by the age `t`: a Weibull that gives both shares is a best answer. With `y ≥ x` there is one at most. With `y < x` there are none, one or two, by a ceiling `C` from the ages and the group's share; with two, both are peaks, and the only best answers. | The same, but the second group in a window that ends at `t`, from the start | `cutShares_best`, `cut_off_count`, `cut_off_one`, `cut_off_two_best` | `CutOffGroups.lean` |
| **More than one peak, for any data**: exactly if the curve of the best log-likelihood at each shape has two humps, one after the other. Each is three shapes, low, high, low, with a best scale at every shape from the first to the last. | Any rows, any truncation; some row says something | `more_than_one_peak_iff`, `Hump.peak` | `FiveShapes.lean` |
| That is five shapes, low, high, low, high, low, if every shape has a best scale. All have one if some unit is known to have failed, in a window without an end, and some unit is known to have lived past the start of its window. | Any rows, any truncation; some row says something | `five_shapes_iff`, `every_shape_has_best` | `FiveShapes.lean` |
| Two Weibulls are level points and equally high exactly if five equations hold, each of them linear in the counts. Every peak is a level point. | Any rows, any truncation | `level_tie_iff`, `IsPeak.level` | `EqualPeaks.lean` |
| Two Weibulls that make every row equally likely are equally high for all counts (at other counts they need not be the peaks). In any other tie, more units in a row that one of the two makes more likely break it, and fewer break it the other way. | The same | `tie_lasts`, `tie_breaks` | `EqualPeaks.lean` |
| With the other rows held, two best answers that do not agree on a row are there at countably many counts of that row at most. | The same | `ties_countable` | `EqualPeaks.lean` |
| The mean of the log of a polynomial's size over `N` points of a ring about 0, less that on a smaller ring, over the log of the ratio of the two radii, goes to the number of its zeros as `N` grows, if all of them are inside the smaller ring. The error for each `N` is written out. | Any polynomial | `ring_count`, `ring_count_tendsto` | `TurningCount.lean` |
| If places with no point in common hold one level point each, and there are at least as many as the level points in the ring, each counted as often as it counts, then every place holds exactly one, each counts once, and none is elsewhere. | Any ring | `brackets_hold_one` | `TurningCount.lean` |
| With the slope in `log k` above 0 at one scale and below 0 at a larger one, and the slope in the shape not 0 between them, that shape has no level point. | Any rows, any truncation, a Weibull | `no_flat_between` | `TurningCount.lean` |
| **No peak at small shapes**: a shape `B` from the data up to which no Weibull is a peak. There is one exactly if some unit that ran for a while is known to have failed, not at once and not in a window with two ends. | Any rows, some unit watched from the start that lived to some age | `no_flat_small`, `no_peak_small`, `small_end_iff` | `SmallShapes.lean` |
| **No peak at large shapes**: a shape `B` from the data from which on no Weibull is a peak. There is one if no one age explains every row: some unit is known to have failed by an age before `P`, and before the end of its window. `P` is the greatest age to which a unit was seen to run after its entry. | Any rows | `no_flat_large`, `no_peak_large`, `large_end_there` | `LargeShapes.lean` |
| **The count of the peaks**: cut the shapes between the two ends into strips. On each either no point has both slopes 0, or the slope of the likelihood on the curve of the best rates moves one way and is not 0 at the ends. Then there are exactly as many peaks as strips on which it goes from above 0 to below 0. | Any rows that say something | `peaks_counted`, with the two ends `peaks_counted_whole`; one strip `peaks_on_strip` | `CurvePeaks.lean` |
| **The same with the page's three kinds of strip**, each shown by ranges of numbers: how far the best rate can be from a line, and in what range the slope of the curve and the slope of that are. | The same | `peaks_counted_page`; `rate_near`, `slope_in_range`, `bend_in_range`, `first_by_start`, `first_by_rate` | `StripKinds.lean` |
| **The count of the peaks by going round them**: go round a stretch of shapes in the complex plane. The number of times that the slope of the curve turns round 0, less one, is the number of places inside at which it is 0. With as many sign changes known in the stretch none is missed, and the peaks are those from above 0 to below. With the page's theorems for shapes near 0, for very large ones and for fine strips. | The same, and a Gumbel and a GumbelLEV by their ages | `page_ring`, `turns_by_arcs`, `peaks_in_rings`, `peaks_by_rings`; `no_level_small` and its like, `no_level_large`; `peaks_by_fine_strips`; `gumbel_peaks`, `gumbelLEV_peaks` | `RingPage.lean`, `RingLevel.lean`, and the others of `notes/turning_count.md` |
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
| **A Weibull with an offset.** `x1` is the first age at which, or by which, a unit is known to have failed, and the offsets are those before it: from an offset after `x1` on that unit has no chance to fail by then. A *peak* in these rows is a point near which nothing is higher, in the offset, the scale and the shape at once (a *top* above) | | | |
| Its log-likelihood is that of a Weibull without an offset on the ages less the offset, with 0 for an age before it. | Any rows, any truncation; an offset before `x1` | `offsetLogLik_less` | `OffsetRows.lean` |
| **The guarantee**: no such Weibull with a shape of 1 or more is above a number that is at least every peak with a shape above 1, every Exponential with an offset and every Gumbel. | Any rows, late entry, no window with an end; a failure at the known age `x1`, and a unit seen alive later than that after its entry | `offset_guarantee` | `OffsetBest.lean` |
| So the upper limit over those shapes is a number, and the highest of the three. If one of these Weibulls is above every Exponential and every Gumbel, there is a best one, its shape is above 1, and it is a peak. | The same | `offset_upper_limit`, `offset_best_exists` | `OffsetBest.lean` |
| The best Exponential is a formula, `R (log(R / S) - 1)`, with `R` failures and `S` the time watched after `x1`; it has the offset `x1`. And the guarantee with that formula. | Failures at known ages and units still running, late entry; a failure at the known age `x1`, and a unit seen alive later than that after its entry | `offset_exponentials`, `offset_guarantee_followed` | `OffsetBest.lean` |
| Where all units were there from the start every peak has a shape above 1. | Failures at known ages, at least one, and units still running, no late entry | `offset_peak_shape` | `OffsetBest.lean` |
| **Over all shapes there is no upper limit**: the log-likelihood grows without limit as the offset comes to `x1`, at any scale and any small enough shape. | Any rows, any truncation; a failure at the known age `x1` | `offset_no_limit`, `offset_climbs`, `offset_no_best` | `OffsetNoLimit.lean` |
| **There is one if the first failure is known by an age alone**: the highest of the peaks, of any shape, and the Gumbels. The log-likelihood falls without end as the offset comes to `x1`, and if a Weibull is above every Gumbel there is a best one, and it is a peak. | Any rows, no truncation; a unit found failed at `x1`, none failed at the known age `x1`, and a later failure at a known age or in a range that starts after `x1` | `any_shape_guarantee`, `any_shape_upper_limit`, `any_shape_falls`, `any_shape_best_exists` | `OffsetAnyShape.lean` |
| At a held offset there is one point at most at which the slopes in the scale and in the shape are 0, and it is the best there. Its shape is above 1 exactly if `G` is above 0, and below 1 exactly if `G` is below 0: the mean log age of the failures less the mean of the log over the time watched, ages from the offset. | Failures at known ages, at least one, and units still running; late entry | `offset_stationary_is_best`, `offset_stationary_side`; of a peak `offset_peak_side` | `OffsetLateEntry.lean` |
| **The count of the peaks by cells**: if on each cell the slope of the profile has one sign, or its second derivative has one and the slope a sign at both ends, the signs agree where cells meet, and the profile rises all the way or falls all the way after the last cell, there are exactly as many peaks as cells on which the slope goes from above 0 to below 0: one on each. | Any likelihood `L t s` with one best `t` at each `s`, that moves continuously, and no other `t` that is a peak at that `s` | `cells_counted`; which cells hold one `cell_holds_one`; with peaks where cells meet `runs_counted` | `OffsetCells.lean` |
| The same for a Weibull with an offset; the peaks in all three parameters are as many as those of the profile, the highest log-likelihood at each offset. | Rows without truncation, a failure at a known age or a range from `x1` or later; or failures at known ages and units still running, late entry. A best scale and shape at each offset before `x1`: without late entry exactly if no one age explains every row | `offset_peaks_counted`, `offset_profile_peaks`, `offset_peaks_counted_borders`; `offset_best_each` | `OffsetCount.lean` |
| **What is worked out for the data at hand**: in this row and the next eight every condition is an inequality between numbers that SurPyval works out and checks. *On a cell of offsets* there is one best scale and shape at each offset, close to a line; the slope of the profile and its second derivative are known to within those numbers; so it rises, falls, has one peak or one valley there, and no peak on it is higher than a number. | Rows of all four kinds, and with late entry failures at known ages and units still running; two charts: `1 / (x1 - offset)`, and its log | `cell_best`, `cell_slope`, `cell_bend`, `cell_hill`, `cell_height`; the numbers from the rows `far_cell`, `near_cell` | `OffsetCellBound.lean`, `OffsetRowBounds.lean` |
| Where the offset passes the age of a unit still running, an age of entry or the start of a range, what such a row adds and its slopes are small there, by numbers; and the profile still rises, or falls, all over the cell. | The same | `far_running_passes`, `far_entry_passes`, `far_interval_passes`, `far_left_changes` and their near twins; `passing_rises`, `passing_falls` | `OffsetPassing.lean`, `OffsetCellBound.lean` |
| A peak can be at such an age: for shapes below 1 there is just one on the cell, at the age; for shapes above 1, up to 2, there is at most one, before the age or at it. How high it can be. | Rows of all four kinds, no late entry | `far_kink_at_age`, `far_kink_before_age`, `far_kink_height` and their near twins | `OffsetKinks.lean`, `OffsetKinkCells.lean` |
| Next to a first failure at a known age the profile rises all the way to it. | Rows of all four kinds, no late entry, a failure at the known age `x1` | `rises_next_to_failure`, `rises_to_first_failure`; without ranges also `rises_in_corner`, `rises_in_checked_corner` | `OffsetEnds.lean`, `OffsetCorner.lean` |
| Next to a first failure known by an age alone it falls all the way. | Rows of all four kinds, no late entry; no unit known to have failed at `x1` itself, only by `x1` or later | `falls_next_to_first`, `falls_to_first_found` | `OffsetEnds.lean` |
| With late entry, on a cell where `G` is below 0 there is no peak with a shape of 1 or more. If `G` is below 0 as the offset runs off, no Gumbel is above the best Exponential with an offset. | Failures at known ages and units still running, late entry; for the last all units entered late | `far_cell_no_peak`, `near_cell_no_peak`; `gumbels_below_exponentials` | `OffsetLimits.lean` |
| **All peaks are found**: the peaks in offset, scale and shape at once, of every shape, are exactly as many as the cells with one; each is on such a cell, and no higher than the number of the cell. With late entry the same of the peaks with a shape of 1 or more. | Cells that cover all offsets, from the furthest to one of the two rows on the first failure; rows as there | `offset_peaks_found`; with late entry `late_peaks_found` | `OffsetVerified.lean` |
| **The fit is the best**: no Weibull with an offset before `x1` and a shape of 1 or more is above `top`, the highest of the numbers of the cells, one for the Exponentials with an offset and one for the Gumbels (each from numbers too: a formula, or a fitted one and its slopes). So if the log-likelihood of the fit is `top - gap` or more, none is better than it by more than `gap`. | The same, with a failure at the known age `x1`; no late entry, or failures at known ages and units still running | `offset_fit_guaranteed`, `offset_fit_within_gap`; with late entry `late_fit_guaranteed`, `late_fit_within` | `OffsetVerified.lean` |
| The same over every shape. | No late entry; the first failure is known by an age alone | `any_shape_fit_guaranteed`, `any_shape_fit_within` | `OffsetVerified.lean` |
| **The bounds of `method="guaranteed"`**: the region whose ends they are leaves out the true Weibull in 5 tests of 100 at most, with a level of 95%, over the tests that could have been run and the draw of the deals. | Any number of independent units, each watched in a way of its own that has nothing to do with when any of them fails: failures at known ages, units still running, found failed, failed between two ages; late entry and right truncation | `guaranteed_weibull`, `guaranteed_weibull_any_order`; for other laws `guaranteed_region`, `guaranteed_any_order` | `GuaranteedWeibull.lean`, `GuaranteedRegion.lean` |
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
| With an offset, **that the fit has the best one**. On a piece of the offsets no correlation is above a number worked out from the two ends of the piece (`offset_piece_ceiling`), and none is on the last piece, up to the first plotted age, above another (`offset_last_ceiling`). If pieces cover every offset, and no ceiling is above the correlation of the fit by more than `eps`, no offset has a correlation higher than the fit's by more than `eps`. If besides an offset is known that is as good as both ends, there is a best offset. | Any plot that rises: ties, units still running and any such positions. The offset is held below the first plotted age, or below an earlier age by which a unit had failed | `offset_piece_ceiling`, `ages_piece_ceiling`, `offset_last_ceiling`, `offset_ceiling_of_pieces`, `offset_ceiling_of_cuts`, `offset_fit_within`, `offset_fit_proven_first`, `offset_fit_proven_before` | `PlotPieces.lean` |
| With an offset, that there is no best one: the correlation falls on all of the first piece by a test at its two ends, and the ceilings of the others are below the correlation of the ages themselves. (The program that cuts the pieces, and the rounding of its numbers, are not covered by these two rows.) | The same | `first_piece_falls`, `offset_none` | `PlotPieces.lean` |
| With three different plotted ages the correlation has one peak at most in the offset. It is where the line goes through the mean point of each age, and there it is the best offset. Whether there is one is two comparisons of a ratio of the ages with one of the mean positions. | Three ages, each perhaps of several points, with mean positions that rise | `three_ages_one_peak`, `three_ages_best_iff`, `three_ages_line`, `three_ages_best_exists_iff` | `ThreeAges.lean` |
| The fitted place and spread of the ages `u + b z` are those of the `z`, moved by `u` and stretched by `b`. So `betaHat / beta` and `betaHat log(alphaHat / alpha)` are the same whatever the true Weibull. | Positions that depend on the order of the rows and on which of them failed, and on nothing else; either direction of the line | `pivot`, `pivot_ratios`, `pivot_weibull`, `pivot_ray` | `PlotPivot.lean` |
| The slope of the line by y on x is the square of the correlation times that by x on y; they are the same exactly if the points are on a line. | Any plot that rises | `slope_two_ways`, `slope_two_ways_eq`, `ray_two_ways` | `PlotPivot.lean` |

**What is not in Lean:**

- That the package's search finds these peaks, and its arithmetic. The theorems are about the exact likelihood. For the ceiling of a Weibull every
  inequality that SurPyval uses has its theorem (the table below). Two things are outside: that the code works out the numbers which the theorems name
  (its formulas, the scaling of the log ages, the rows made into stretches), which was read and tested, not proven; and that its floating point numbers are
  rounded outwards (`surpyval/utils/enclosures.py`).
- Of a Weibull by spacings, moments and least squares: rounding; that the steps without a search by spacings are in the end squared (`direct_moments_and_spacings.rst`, Theorem 5) and how far
  off SurPyval says that they are; and which offsets are best for the data that Theorem 34 of `other_measures.rst` leaves open. Of the other families these files have
  least squares in windows (Theorems 35 and 36), for the Exponential and the Rayleigh moments in windows (Theorem 39), and for these, the Gamma and the LogNormal moments with an offset (Theorem 5), alone; and by least squares not that the fit of a Normal, Logistic, LogNormal or LogLogistic is the best answer, only that there is one.
- Of the probability plots: whatever is about chance (that the bounds from the pivot are exact, and that the line goes to the truth), how many peaks there are over
  the offset for more than three ages, and the offset of an Exponential or a Rayleigh (Theorems 29 and 31 of `other_measures.rst`, Lemma D, the second
  half of 27, and the paragraph after Theorem 1).
- Of a Weibull with an offset: that SurPyval works out the numbers of the cells rightly, its rounding, and its search (`offset_cells.py` and the files beside it). Nor anything of the count for a LogNormal or a LogLogistic with an offset.
- The ceiling for a Gumbel and a GumbelLEV. A Gumbel is a
  Weibull on `exp(y)`. A GumbelLEV is one with the ages turned round; but then a failure at the end of its window is one at the start of it, which the
  theorems do not allow (`Row.Legal`).
- How many peaks one curve has, for data other than the 200 units: `exactly_three` is for those. For any rows the theorems are in Lean (`peaks_counted_page`, `peaks_by_rings`), but **for other data the arithmetic of the strips rests on the program** (`_curve_count.py`): that the sums of Theorems 16 and 17 are below 0, that its ranges hold what `StripData` asks for or (d) holds, that the ranges do not hold 0, and the signs at the ends. The shapes of the strips are above 0 (`CurvedStrip`), so a count that begins at the shape 0, as the program's does where every window starts after 0, is on the page but not in Lean. For the 200 units the ends are done by hand and the strips by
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
- Of `offsets_mixtures.rst`: all that is about another family than the Weibull, a known hazard ratio, the mixtures and the cured shares, and for the Weibull with an offset that there is no limit to the number of peaks over all data (Theorems 6 and 7a) and that it is finite on given data (7b).
- For the Weibull with an offset, that the cells of given data are of the kinds that `offset_peaks_counted` asks for, and how high its peaks and the best Gumbel are. That is a computation with enclosures, and Theorems 8 (how the slopes are bounded on a cell), 9, 9a and 10,
  10a (a) and (b), and the numbers of 10b, which it rests on, are not here; nor is the bound of Theorem 11 on how far a fit is below the highest peak, nor the cells with `G` below 0 of Theorem 11b (a). Of Theorem 9b only the count is here, with a peak at the age that the offset passes; that there is one is not.
  Of the last sentences of Theorem 11a: that the Gumbels are no higher than the Exponentials where `G` is below 0 at `s = 0`.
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

This table is of the strips alone. The theorems on the rings, the other ends and the fine strips are in Lean too (`notes/turning_count.md`), and `_curve_turns.py`, `_curve_ends.py` and `_curve_fine.py` use them; nobody has set out their hypotheses beside those files in this way.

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

### logistic_solved

What was tried and found: [`notes/logistic_solved.md`](notes/logistic_solved.md).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The unknowns, `LogisticPO` | The likelihood is that of the Logistic with the spread `sigma` and the middles `mu + sigma g'z`, and the best answers are the same. | all four kinds | `logisticPO_lik_eq`, `logisticPO_best_iff` | `LogisticSolvedOdds.lean` |  |
| The unknowns, `PO(LogLogistic)` | The likelihood is that of `LogisticPO` at `log alpha`, `1 / beta` and `g` on the logs of the ages, less what does not hang on the parameters, and the best answers are the same. | all four kinds | `loglogisticPO_lik_eq`, `loglogisticPO_best_iff` | `LogisticSolvedOdds.lean` |  |
| The unknowns, `AFT(LogLogistic)` | The likelihood is that of the regression of `LogisticAges.lean` at `log alpha` and `-g`. | all four kinds | `loglogisticAFT_lik_eq` | `LogisticSolvedOdds.lean` |  |
| Theorem 1 | There is one best answer at most. | all four kinds, and the rows determine the unknowns | `logisticPO_one_best`, `loglogisticPO_one_best` | `LogisticSolvedOdds.lean` | Convexity is not said again: it is of the numbers of the line, `lineLogLik_concave` and `lineLogLik_strictConcave` |
| Theorem 2 (a) | There is a best answer exactly if no direction with `b` not falling agrees with every row. | a failure at a known age or between two | `logisticPO_exists_iff`, `loglogisticPO_exists_iff` | `LogisticSolvedOdds.lean` |  |
| Theorem 2 (b) | There is one exactly if no direction at all agrees and the highest place of all has `b > 0`. | units running or failed by an age only | `logisticPO_exists_iff_looked`, `loglogisticPO_exists_iff_looked` | `LogisticSolvedOdds.lean` |  |
| Theorem 3 | Newton's steps go to the best answer from any start with `b > 0`. | all four kinds | `logisticPO_newton`, `loglogisticPO_newton` | `LogisticSolvedOdds.lean` | The last sentence: that whole steps are taken from some step on, and how fast the distances then fall |
| Theorem 4 | One look says that there is one best answer, how far below its the likelihood is, and how far off it is. | all four kinds | `logisticPO_verified`, `loglogisticPO_verified` | `LogisticSolvedOdds.lean` |  |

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
- `SurpyvalProofs/TwoGroups.lean`, `CutOffGroups.lean`, `FiveShapes.lean`, `EqualPeaks.lean`: **`equal_peaks.rst`**: Theorem 1, Theorem 2,
  Theorem 4, and Theorems 5 and 6. (Its Theorem 3 is in `LateEntry.lean` and `NoWindows.lean`.) `reachLog_top` and `cutCeiling_eq` show that the ceiling `C` is reached.
- **`turning_count.rst`, all of it**, theorem by theorem in `notes/turning_count.md`:
  - `SurpyvalProofs/RingTurns.lean`: the argument principle, which Mathlib does not have, for a loop that holds a convex stretch of the plane: a function turns round 0 as often as it has zeros inside, each as often as it counts (`turns_eq_zeros`). `RingArcs.lean`: half of the turns are enough (`half_turns`), and they are known from finitely many values (`turns_by_arcs`). `RingLik.lean`: what is followed round the ring is the slope of the log-likelihood (`lik_along`). `RingMeans.lean` and
    `TurningCount.lean`: Theorem 1 (`ring_limit`, `ring_count`).
  - `RingZero.lean`, `RingRows.lean`, `RingCount.lean`, `RingLevel.lean` and `RingPage.lean`: Theorems 2 to 4. `page_ring` says at once what a ring gives that was checked on its edge (`page_setting`: the ring of the page is one), and `peaks_in_rings` and `peaks_by_rings` count the peaks from ring to ring.
  - `EtaSigma.lean`, `RingBounds.lean` and `RingSmall.lean`: Lemmas 1 to 3 (`eta_sigma`, `ring_shape_bounds`, `eta_bounds`, `eta_small`).
  - `Pieces.lean` and `PiecesRare.lean`: the rows taken apart into pieces, and Theorem 5, the shapes near 0 (`no_best_small`, `no_level_small`, `no_level_small_rate`, `no_level_small_rare`). `LatePieces.lean`: Theorem 6, the very large ones (`no_level_large`, `no_level_large_first`).
  - `FineStrips.lean`: Lemma 4 and Theorem 7 (`fine_strip`, `no_level_between`, `fine_strip_small`, `peaks_by_fine_strips`). `Brackets.lean`: the peaks counted from stretches with one level point each (`peaks_by_brackets`).
  - `GumbelRows.lean`: the peaks of a Gumbel and of a GumbelLEV are those of a Weibull on other ages (`isGumbelPeak_iff`, `isLevPeak_iff`), so that all of this holds for them.

  **Not in Lean:** the program, its rounding, and the bounds that it works out for a set of data.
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
- `SurpyvalProofs/TruncatedLaws.lean`, `TruncatedLimits.lean`, `TruncatedBest.lean`, `TruncatedTouch.lean`, `TruncatedBeside.lean`, `TruncatedCurves.lean` and `TruncatedWeibull.lean`: Theorems 1 to
  6 of `truncated.rst` with its corollaries, for the Weibull. `numberToBeat` is the page's `B`. `notes/truncated_weibull.md` has them one by one, and how the statements read.
- Sixteen more `SurpyvalProofs/Measure*.lean`: a Weibull by the product of spacings (`MeasureSpacings*.lean`, and with an offset `MeasureOffset*.lean`), by moments (`MeasureMoments.lean`,
  `MeasureFiveSteps.lean`) and by least squares (`MeasureSquares*.lean`): Theorems 4, 6, 7, 11 to 16, 18 and 34 of `other_measures.rst` and 1, 5 and 6 of
  `direct_moments_and_spacings.rst`. `notes/other_measures_weibull.md` and `notes/direct_moments_and_spacings_weibull.md` have them one by one.
- `SurpyvalProofs/MeasureMomentsOffset.lean`, `MeasureMomentsOffsetGumbel.lean`, `MeasureMomentsOffsetOthers.lean` and `MeasureMomentsOffsetExamples.lean`: a fit by moments with an offset on units seen
  from the start, Theorem 5 of `other_measures.rst`, without the LogLogistic. `notes/other_measures_moments_offset.md` has it part by part.
- `SurpyvalProofs/MeasureWindowSquares.lean`, `MeasureWindowCorners.lean`, `MeasureWindowCells.lean`, `MeasureWindowEdges.lean`, `MeasureWindowGumbel.lean`, `MeasureWindowOne.lean`, `MeasureWindowTilts.lean`,
  `MeasureWindowLaws.lean`, `MeasureWindowNormal.lean`, `MeasureWindowLogistic.lean` and `MeasureWindowFree.lean`: least squares on units seen through windows, Theorems 35 and 36 of `other_measures.rst`.
  `notes/other_measures_windows.md` has them one by one.
- `SurpyvalProofs/MeasureOffsetSquares.lean`, `MeasureOffsetSquaresBend.lean`, `MeasureOffsetSquaresFar.lean`, `MeasureOffsetSquaresEdge.lean`, `MeasureOffsetSquaresBest.lean` and
  `MeasureOffsetSquaresExamples.lean`: a Weibull with an offset by least squares, Theorems 40 to 42 of `other_measures.rst`.
- The 22 files `SurpyvalProofs/MeasureOffsetWindowSquares*.lean`: the same on units seen through windows, Theorems 43 to 48 of `other_measures.rst`. `MeasureOffsetWindowSquares.lean` has the places, the chances
  and the sum; `...Laws.lean` which law a point of the box is; `...Cells.lean` the pieces and the cells; `...Shares.lean`, `...Ratios.lean` and `...Chances.lean` the chances over a cell; `...Steep.lean` steep laws and
  the pivot; `...Rules.lean`, `...Bends.lean`, `...Growth.lean` and `...Formulas.lean` the second derivatives; `...Parabola.lean`, `...Floor.lean`, `...Loose.lean`, `...Numbers.lean` and `...Steps.lean` the parabola and the way
  the sum goes; `...Cover.lean`, `...Fit.lean` and `...Joined.lean` what the finished cover says; and `...Examples.lean`, `...ExampleNone.lean` and `...ExampleCells.lean` examples.
  `notes/other_measures_offset_squares_windows.md` has them one by one.
- `SurpyvalProofs/MeasureWindowKappa.lean`, `MeasureWindowRanges.lean` and `MeasureWindowRangesChance.lean`: Theorem 36a, the numbers between which the package knows each chance to lie over a rectangle of laws.
  `MeasureWindowBends.lean`, `MeasureWindowBendsRules.lean`, `MeasureWindowBendsFit.lean` and `MeasureWindowBendsKnown.lean`: Theorem 36b, the second derivatives of the sum of squares and the numbers that the
  package puts them between, with those of Theorem 36a put in. They are in the same note.
- `SurpyvalProofs/MeasureWindowNone.lean`, `MeasureWindowNoneLaws.lean`, `MeasureWindowByLimits.lean` and `MeasureWindowOneStep.lean`: Theorem 36c, what the limits settle. There is no best answer where the
  squares rise from a limit, or where one step passes through every point; and there is one where no limit is as near as some member. They are in that note too.
- `SurpyvalProofs/MeasureWindowCrossing.lean`, `MeasureWindowMeans.lean`, `MeasureWindowWeibull.lean`, `MeasureWindowPowerLaws.lean` and `MeasureWindowMoments*.lean`: the moments of units seen through windows, Theorems 37
  to 39 of `other_measures.rst`. `notes/other_measures_window_moments.md` has them one by one.
- `SurpyvalProofs/WindowedLaw.lean`, `WindowedRows.lean`, `WindowedLimits.lean`, `WindowedEnds.lean` and `WindowedReached.lean`: what a window lets through, for a law of a place and a spread whose
  log density is strictly concave, along every way out of the half-plane of its parameters. The limits of the Normal, Logistic, LogNormal and LogLogistic in windows rest on them.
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
- `SurpyvalProofs/PlotPieces.lean`: Theorem 3 of that page, with what follows it. `pieceCeiling` and `lastCeiling` are the ceilings as SurPyval works them out, by the formula for the angle; a stretch is `Settled` if its ceiling is low enough or it is cut in two settled ones.
- `SurpyvalProofs/PlotPivot.lean`: the first half of Theorem 27 of that page, and Theorem 28.
- `SurpyvalProofs/ThreeAges.lean`: Theorem 30 of that page. `ageRatio` is its `ρ(γ)` and `meanRatio` its `ρ*`.
- `SurpyvalProofs/OffsetRows.lean`: a Weibull with an offset, an Exponential with an offset and a Gumbel, each by its density and its share still running (`Lifetime`), rows whose windows can start at any age or from the start, and one log-likelihood for all three laws (`lawLogLik`), to compare with the package. With it Theorem 1 (a)
  of `offsets_mixtures.rst` for a Weibull (`offsetLogLik_less`).
- `SurpyvalProofs/OffsetHazards.lean`: the same log-likelihood by the hazard and the hazard summed up, that it is continuous (`offset_continuous`), and that a Gumbel is the limit as the offset goes back without end (`gumbel_limit`).
- `SurpyvalProofs/OffsetBest.lean`: **Theorem 11a of `offsets_mixtures.rst`** (`offset_guarantee`), by another proof than the page's: the Weibulls with a shape of 1 or more that are above a number, itself above every Exponential and every Gumbel, are a closed and bounded set.
- `SurpyvalProofs/OffsetNoLimit.lean`: Theorem 5 of that page for a Weibull, with windows of any kind.
- `SurpyvalProofs/OffsetAnyShape.lean`: Theorem 11b (b) of that page, and of Theorem 10b that the likelihood goes to 0 as the offset comes to `x1`, by another proof (`any_bounded`).
- `SurpyvalProofs/OffsetLateEntry.lean`: Theorems 8a and 10a (c) of that page. `offsetGap` is its `G`.
- `SurpyvalProofs/OffsetCells.lean`: the count of Theorem 11 of that page for any function, with no law in it. `Cell` is a cell of the page in a chart of its own, and `Run` what a function does on it. A cell on which the profile is only known to rise, or to fall, is one too (`Cell.of_rise`, `Cell.of_fall`).
- `SurpyvalProofs/OffsetCount.lean`: that count for a Weibull. `offsetProfile` is `P` at `s = 1 / (x1 - offset)`, with the Gumbels at `s = 0`. The best scale and shape move continuously with the offset (`best_moves`).
- `SurpyvalProofs/OffsetCharts.lean`, `OffsetChartRows.lean`: the two charts of that page, and that the log-likelihood in them is that of the Weibulls with an offset, with the Gumbels at the far end (`far_is_offset`, `near_is_offset`, `far_is_gumbel`).
- `SurpyvalProofs/OffsetCellBound.lean`: Theorem 8 of that page for any likelihood, what is said below Theorem 9, and the heights of Theorem 11. `Checked` are the inequalities that are checked for a cell.
- `SurpyvalProofs/OffsetRowBounds.lean`: that the numbers of Theorem 8 come from the rows of a Weibull, by the ranges of their terms over the cell (`WorkedOut`).
- `SurpyvalProofs/OffsetPassing.lean`: Theorems 9 and 9a.
- `SurpyvalProofs/OffsetKinks.lean`, `OffsetKinkCells.lean`: Theorem 9b with "The bounds for it"; in the second file from the numbers of a cell (`KinkNumbers`).
- `SurpyvalProofs/OffsetEnds.lean`: Theorems 10a and 10b. The derivative of the profile is not used: the best scale and shape at one offset are held, and compared with the next.
- `SurpyvalProofs/OffsetCorner.lean`: Theorem 10.
- `SurpyvalProofs/OffsetLimits.lean`: the cells of Theorem 8a, the last sentence of Theorem 11a, and how high the best Exponential with an offset and the best Gumbel can be.
- `SurpyvalProofs/OffsetVerified.lean`: **Theorems 11 and 11b of that page for the data at hand**, all of the above together. A `CellNumbers` is one cell with its numbers, `SettledCell` says that they settle it, and `Covered` that the cells cover all offsets. Every condition is an inequality between numbers, for real numbers: SurPyval has them as
  intervals that hold them. That it works them out rightly, its rounding and its search are not covered. As a check, and no part of a proof, an independent reader worked out all conditions again by these definitions, to 60 digits and not with SurPyval, for the cells of 180 data sets that it calls proven: all of them held.
- **`guaranteed_bounds.rst`, all of it**: a region that holds the true Weibull with at least its chance, whatever the number of units. `notes/guaranteed_bounds.md` says how the statements read.
  - `SurpyvalProofs/GuaranteedRegion.lean`: **Theorems 1 and 1a**, for independent units of any law whose likelihoods add to 1. This is about the chance over the tests that could have been run, where the rest of this folder is about the data at hand.
  - `SurpyvalProofs/GuaranteedWeibull.lean`: Theorem 2. A `Watch` is how a unit is watched: the ages that cut its time into stretches, and in which of them the age of a failure is seen.
- **`offsets_mixtures.rst`, Theorems 11c to 11h**: the best Weibull with an offset and a shape of 1 or more where every unit has a window of its own, with or without a start and an end. `notes/offsets_mixtures_windows.md` has them one by one, and how the statements read:
  - `SurpyvalProofs/OffsetWindowRows.lean`: the rows, the log-likelihood and the page's coordinates, in the page's own form; `package_rows` says that the log-likelihood is that of `OffsetRows.lean`.
  - `SurpyvalProofs/OffsetWindowChances.lean`: Theorem 11e (a).
  - `SurpyvalProofs/OffsetWindowExplained.lean`: Theorem 11c.
  - `SurpyvalProofs/OffsetWindowCeiling.lean`: Theorem 11d, with no data and no law in it. A `CellSum` is its function.
  - `SurpyvalProofs/OffsetWindowSmooth.lean`, `OffsetWindowBounds.lean`: Theorem 11e (c); in the second file that the derivatives are bounded.
  - `SurpyvalProofs/OffsetWindowPassed.lean`: Theorem 11e (b). `WindowCell.toSum` is the function that it makes of a cell, each row with its own set of ages that are held.
  - `SurpyvalProofs/OffsetWindowSharp.lean`: Theorem 11f.
  - `SurpyvalProofs/OffsetWindowCorner.lean`, `OffsetWindowLate.lean`: Theorem 11g; in the second file (c), for a cell that the corner is on.
  - `SurpyvalProofs/OffsetWindowBest.lean`: **Theorem 11h (a)**, for every offset (`best_by_cells_all`); and for Theorem 11c (b) the likelihood of an offset at the first known age or after it.
  - `SurpyvalProofs/OffsetWindowSettled.lean`, `OffsetWindowJoined.lean`: that the ceilings of Theorems 11d to 11g are what it asks for; in the second file with (b) and (c) of Theorem 11d.
  - `SurpyvalProofs/OffsetWindowEdges.lean`: Theorem 11h (b).
  - `SurpyvalProofs/OffsetWindowOneCell.lean`: an example, one cell with numbers.

As a check of the definitions, and no part of a proof, the conditions were worked out in Python and compared with what SurPyval's `fit`
does. It refused exactly the data that have no best answer by these theorems, on 300 random samples for `LateEntry.lean`, 300 for `LateNormal.lean`, 400 for
`Existence.lean`, and with one covariate 387 for `ExistencePH.lean`, 393 for `LateEntryPH.lean`
and 391 for `OneLookPH.lean`. The log-likelihoods of
`NormalRegression.lean` agree with SurPyval's on 225 fits to 1.1e-15. Those of `OffsetRows.lean`, of all three laws, agree with it on 60 random samples of all four kinds of row, in windows of every kind, at 240 points for each law, to 7.2e-14; and the sign
of `offsetGap` said on which side of 1 the best shape is on 58 samples of 58, with late entry.

Lean 4.37.1 prints for each of these theorems `depends on axioms: [propext, Classical.choice, Quot.sound]`, the three that all of
Mathlib rests on.

With Lean installed, `lake exe cache get` and `lake build` check them, all but `BestOf200.lean` and `CountOf200.lean` with its strips. `#print axioms` at the end of a file must not
name `sorryAx`, which would stand for a step left out.
