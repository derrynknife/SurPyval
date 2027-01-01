# moments_offset_windows.rst: the moments of an offset Weibull seen through windows

Read: not yet

Theorems 1 to 5, whole. All of it is about exact numbers: nothing here covers rounding, or shows that the package's look along the offsets finds every answer. How many answers there can be with more than one window,
or with one that has an end and shapes below 1, is not proven here either.

- **The law** (`MeasureOffsetMomentsLaw.lean`) has an offset `gamma`, any number, a scale and a shape above 0. Its density is `offsetDens`, its window `span a b` is `(a, b]` with `a` a number or minus infinity and `b` a
  number or infinity, its law given the window is `lawGiven`, and `momentGiven` is the integral of `x ^ k` times the density over the window, over that of the density. `dist_given` says that its distribution function is
  the page's `F`, and `moment_is_of_law` that the moments are those of the law.
- **The ages** (`AgesThroughWindows`) are at any ages, with a weight above 0 and a window for each, `a < x <= b`. The page has one unit for each age; here it can be any weight. An answer (`Answer`) has an offset below
  each age, a scale and a shape above 0, and the three sums.
- **Turns.** `TurnsFrom s k f I`: `f` takes turns at `k` points of `I`, and has the sign of `s` at the first. `TakesTurns k f I`: from either sign. `distGap` is the page's `D`.
- **Skewness and spread** are those of the law, `skewOf`, `varOf` and `meanOf`. Of a rising function `R` of an Exponential `S` they are `skewP R`, and `spread R` for the standard deviation over the mean. `W`, `K`,
  `skewP (logRun w)` and `skewP (expRun w)` are the page's `W`, `K`, `G_r` and `P_r`. Where `P_r` is infinite, which is for a `w` of `1/3` or more (`exp_cube_infinite`), the theorems ask for no upper end.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| A function that takes turns | Its slope takes turns at one point less, and at one more for each end at which the function goes to 0. | Any function with a slope | `slope_turns`, `slope_turns_left`, `slope_turns_right`, `slope_turns_both` | `MeasureOffsetMomentsTurns.lean` | |
| Theorem 1 (1) | If the means are the same the difference of the distribution functions takes turns at two points; if not at three, and from above 0, the first has the higher mean square. | Any two different laws with a continuous distribution function and a finite third moment | `same_mean_turns`; an example `two_turns_met` | `MeasureOffsetMomentsTurns.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 1 (2) | If the mean squares are the same too it takes turns at three; if not at four, and from above 0, the first has the lower mean cube. | The same | `same_square_turns`; an example `three_turns_met` | `MeasureOffsetMomentsTurns.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 1 (3) | If the mean cubes are the same too it takes turns at four. | The same | `same_cube_turns`; for any number of moments `same_moments_turns`, `next_moment`; an example `four_turns_met` | `MeasureOffsetMomentsTurns.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 2 (1) | `N` is 0 throughout only if the two hazards are the same but for a constant, and else on no stretch. | Any two offsets, and shapes and scales above 0 | `N_zero_iff`, `N_on_a_stretch`; that they are about the log of the density `logSlope_is_slope` | `MeasureOffsetMomentsSlopes.lean` | |
| Theorem 2 (2) | `N` never takes turns at four points. | The same | `N_four_turns` | `MeasureOffsetMomentsSlopes.lean` | |
| Theorem 2 (3) | It takes turns at three only if both shapes are above 1 and the earlier law has the higher one, from below 0, or both below 1 and it has the lower one, from above 0. | The same, with different offsets | `N_three_turns`; examples `high_first_met`, `low_first_met` | `MeasureOffsetMomentsSlopes.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 3 (1) | Two different Weibulls with the same three moments in a window that starts no earlier than both are Exponentials with the same scale. | Any window `(a, b]`, also without a start or an end | `both_before`; an example `exponentials_same` | `MeasureOffsetMomentsWindow.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 3 (2) | In any case that is so, or both shapes are below 1 and the offsets are different. The later law then has the higher shape, which the page does not say. | The same | `both_below_one`; an example `low_partner` | `MeasureOffsetMomentsWindow.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 3 (3) | Without an end the earlier one starts before the window. | A window without an end | `earlier_before_window`; an example `low_partner` | `MeasureOffsetMomentsWindow.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 3 | What this says of the answers with one window for all units: with a shape above 1, or of 1 and an offset after the start, there is only one; with a shape of 1 and an offset no later than the start the answers are all such offsets; else there is at most one that starts no later than the window, and without an end at most one later. | Ages through one window | `high_shape_only`, `exponential_answers`, `law_of_exponential`, `low_shapes_two`; examples `only_answer_met`, `two_answers_met`, and for every Weibull and all windows `some_ages` | `MeasureOffsetMomentsWindow.lean`, `MeasureOffsetMomentsExamples.lean` | |
| The functions `W` and `K` | Both strictly rise, `W` from 0 to infinity and `K` from the skewness of the log of an Exponential (a Gumbel's) to infinity; `W = 1` and `K = 2` at 1; and there is one `w` for `G_r` and one for `P_r`, with the formula of the page for `P_r`. | Any `t > 0`, any `r` | `one_ratio`, `W_mono`, `K_mono`, `K_reaches`, `gumbel_end`, `W_one`, `K_one`, `one_gompertz`, `one_lomax`, `exp_skew`, `exp_cube_infinite` | `MeasureOffsetMomentsLimits.lean`, `MeasureOffsetMomentsRange.lean` | that a Gumbel's skewness is -1.1395 as a number |
| Theorem 4 (1) | For `r < 1` a Weibull that starts before the entry has the three moments just if the skewness is between `G_r` and `K_r`, which is above it; and its shape is above 1. | Any mean after the entry, any variance above 0 and any skewness | `entry_low`; an example `entry_low_met` | `MeasureOffsetMomentsEntry.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 4 (2) | For `r > 1` just if it is between `K_r` and `P_r`; and its shape is below 1. | The same | `entry_high`; an example `entry_high_met` | `MeasureOffsetMomentsEntry.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 4 (3) | For `r = 1` just if it is 2; and then the Exponential with any such offset, and no other. | The same | `entry_one` | `MeasureOffsetMomentsEntry.lean` | |
| Theorem 4 (4) | One that starts at the entry or later has them just if the skewness is `K_r` or more; there is then one only, with the shape and the offset of the page. | The same | `entry_after` | `MeasureOffsetMomentsEntry.lean` | |
| Theorem 4 | What this says of the answers: for `r < 1` and for `r > 1` when there is one, when none, and when two; and one at most starts before the entry. | Ages through one late entry without an end, not all the same | `low_answers`, `high_answers`, `entry_unique`; an example `two_answers_met` | `MeasureOffsetMomentsEntry.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 5 (1) | With each offset goes one Weibull at most that has the mean and the mean square; and the answers are the offsets at which its mean cube is that of the ages. By Theorem 37 of `other_measures.rst`. | Ages, each through a window of its own, if the windows have an order | `one_at_offset`, `answer_by_third` | `MeasureOffsetMomentsAlong.lean` | |
| Theorem 5 (2) | Near an offset that has one all have one, and its mean cube is continuous; so there is an answer between an offset with one above that of the ages and one with one below. | The same | `near_offsets`, `answer_between`; an example `between_met` | `MeasureOffsetMomentsAlong.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 5 (3) | With one window for all, along offsets no later than its start and without the shape 1, the mean cube strictly rises or strictly falls. | Ages through one window with a start | `one_way_before`; an example `between_met` | `MeasureOffsetMomentsAlong.lean`, `MeasureOffsetMomentsExamples.lean` | |
| Theorem 5 | If an answer has the shape 1 and an offset no later than the start of each window, every such offset with this scale is an answer. | Ages through any windows | `exponential_offsets` | `MeasureOffsetMomentsAlong.lean` | |

**Where the Lean proof is another than the page's.** In Theorem 4 the limits of the skewness are not taken along sequences on which `w(t)` has a limit: with `w` held the spread is above or below `r` near the end of the
range, so `w(t)` is past any held `w` there, or between any two about its limit. In Theorem 5 (2) the scale and the shape near an offset are found between two scales and two shapes about the one that is there, and nothing is
asked of shapes far from it.

**Found on the page.** No theorem is false. One sentence of *In plain words* is not exactly true: that with a shape of exactly 1 every offset before the window gives the same ages. That is so where the answer's own offset
is no later than the start of the window; an Exponential that starts after it is the only answer, as Theorem 3 says (`high_shape_only`). Two steps of the proof of Theorem 4 could say more. The bound under the means, a multiple
of `(1 + s)^(2 t + 2)`, is for the mean square; the limits of the skewness need the mean cube too, for which it is `(1 + s)^(3 t + 3)`. And those limits have `t` moving together with `w`, where the limits before them are for a
held `t`; the bounds are the same for all `t` up to a number, so that it holds.

**Tried against the package.** The definitions of the density, the window and the moments were written out in Python, with integrals worked out apart from the package. The 26 answers that `answers` of
`moments_offset_windows.py` gave for 60 random samples, with one late entry, one window, and windows of their own, have the three sums to within `4e-15` of them. `K_r`, `G_r` and `P_r` agree with `limits_of` to
ten figures or more at twelve values of `r` from 0.2 to 2.5 (`P_r` by an integral where `w` is below 0.28).
