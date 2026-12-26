# Machine-checked proofs

[Lean](https://lean-lang.org) checks every step of the proofs in this folder. What is left to a reader is whether a
theorem says what it should: its statement and the definitions in it.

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
- `SurpyvalProofs/Between.lean`: the same for the log-likelihood of a Weibull on any data (`exists_peak_between`).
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
  no more than three is not proven.
- `SurpyvalProofs/NoWindows.lean`: a Weibull without truncation, any mix of failures, running units, units found failed and
  ranges. If a failure has a known age, or the ranges have two different ends, two tops are the same point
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
  ranges, with late entry or without. It does not hold for right truncation in general, and the covariates have to have full rank.
  It does not say how many peaks there are, nor that a peak is the best answer.
- `SurpyvalProofs/OnePeakPH.lean`: Weibull regressions with one peak at most, for any number of covariates of full rank. The data are
  failures at known ages and units still running, with late entry (`ph_one_top_followed`), or rows of any kind without windows,
  with a failure at a known age or enough different ends (`ph_one_top_no_windows`). A top is higher than every other
  regression, and so is a point at which all slopes are 0 (`ph_top_is_best_followed`, `ph_flat_is_best_followed`, and the same
  with `no_windows`). It does not say that there is one. For one sample, without covariates, the last is
  `flat_is_best_followed` and `flat_is_best_no_windows`.
- `SurpyvalProofs/ExistencePH.lean`: when a Weibull regression without truncation has a best answer. The covariates have full rank, and
  some failure has a known age or some range starts after the age 0. There is a best answer exactly if no rule, an age for each unit
  whose log is linear in its covariates, explains every row, and no mix of the covariates pushes every unit the way its row
  allows (`ph_best_iff_no_windows`). There is only one (`ph_one_best_no_windows`).
- `SurpyvalProofs/LateEntryPH.lean`: when a Weibull regression on failures and running units with late entry has a best answer. The
  covariates have full rank. If some unit was watched from the start, the two conditions of `ExistencePH.lean` decide
  (`ph_best_iff_from_start`). If every unit came late, the likelihood also has to rise from the best law whose hazard is constant in
  the log of the age (`ph_best_iff_late`). Those laws are the limit as the shape goes to 0 (`edge_is_limit`, `edgeSlope_is_slope`).

As a check of the definitions, and no part of a proof, the conditions were worked out in Python and compared with what SurPyval's `fit`
does. It refused exactly the data that have no best answer by these theorems, on 300 random samples for `LateEntry.lean`, 400 for
`Existence.lean`, and with one covariate 387 for `ExistencePH.lean` and 393 for `LateEntryPH.lean`.

Lean 4.37.1 prints for each of these theorems `depends on axioms: [propext, Classical.choice, Quot.sound]`, the three that all of
Mathlib rests on.

With Lean installed, `lake exe cache get` and `lake build` check them. `#print axioms` at the end of a file must not
name `sorryAx`, which would stand for a step left out.
