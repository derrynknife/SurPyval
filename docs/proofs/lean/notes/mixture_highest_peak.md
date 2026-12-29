# mixture_highest_peak.rst in Lean

Read: READY at 31444eefe

Files `MixtureHighestPeak*.lean`. All eight statements of the page, whole. A part is `θ = (b, c)`, `c = a b`, `z = b y - c`; the first two theorems are stated in `(a, b)`. A row is a number of failures at one age, or of units last seen running at one. The numbers of units are any numbers above 0
(in Theorems 3 and 5 to 7 also 0), whole or not. A *peak* is a local maximum with every weight above 0, not only a strict one.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| "The turn about an age" | At a peak the slope along `c` is 0, and along the turn about any age the slope is 0 and the second slope not above 0 | failures, running units; the other parts any laws | `peak_slopes` | MixtureHighestPeakTurn | |
| Theorem 1 (a) | Every part of a peak has an age with `-1.35 <= z <= 0.8066` | failures; the other parts any laws | `age_near` | MixtureHighestPeakShapes | |
| Theorem 1 (b) | At such an age `b δ < ν + 2.7` | the same | `shape_limit` | MixtureHighestPeakShapes | the 3.55 of the text, which is computed |
| After Theorem 1 | `b d < ν + 2.7` for the smallest gap `d` and the largest ratio `ν`; without ties 3.7 | the same | `shape_limit_all` | MixtureHighestPeakShapes | |
| Theorem 2 | `y1 < a < yM`, `b D tanh(b D / 4) >= 1`, so `b D > 2.087` | the same, two ages or more | `other_edges`, `least_spread` | MixtureHighestPeakShapes | |
| After Theorem 2 | So every part is in `G0`, and within `1.35 / b` of an age whose gap is below `(ν + 2.7) / b` | the same | `in_G0` | MixtureHighestPeakShapes | |
| "What is at the edges that were cut off" | As a weight goes to 0 the likelihood goes to that of one Weibull | failures, running units | `weight_to_zero` | MixtureHighestPeakSlopes | that `b → ∞` holds the runaways, a remark |
| Theorem 3, first sentence | `Q` with an eigenvalue above 0: no point of the line of two equal parts is a local maximum, and next to it there are better mixtures | failures, running units; the best single Weibull is the only one, as with failures at two ages | `better_mixtures`, `equal_parts_no_peak` | MixtureHighestPeakEqual | that both cases happen, which is computed |
| Theorem 3, last sentence | Both eigenvalues below 0: every point of that line at the best single Weibull is a local maximum | the same | `equal_parts_peak` | MixtureHighestPeakEqual | |
| Lemma 1 | The share of the steepest part in a running unit against its share in a failure, and against that in a later running unit | any number of Weibulls | `shares_of_steepest` | MixtureHighestPeakShares | |
| Theorem 4 | Every part of every peak has `b d < L`; the example of an `L` | any number of Weibulls, failures and running units | `shapes_with_running`, `example_limit` | MixtureHighestPeakRunning | |
| "The other edges with running units" | `b (y_last - y1) > 1` and `a > y1` | the same, failures at two ages | `edges_with_running` | MixtureHighestPeakRunning | |
| Theorem 5 (a) | The bound with every weight at once | any number of parts, any `h` with planes above it | `box_height` | MixtureHighestPeakHeight | |
| Theorem 5 (b) | The bound with the weights in a polygon | the same | `box_height_polygon` | MixtureHighestPeakHeight | |
| Theorem 5 (c) | At a point with the best weights there, no part's sum is above `N`, one with weight has `N`, and the bound is an equality | the same | `point_height` | MixtureHighestPeakHeight | |
| The planes of Theorem 5 | For every law of the first page the log of a row is concave in `(b, c)`, for a failure, a running unit, one found failed and a range; a concave function is below each plane that touches it | any row, no window | `families_concave`, `below_plane` | MixtureHighestPeakHeight | |
| After Theorem 5, the loss | Bound (b) is at most the highest `ℓ` on the box plus `K κ²`, `K` from the bounded set and the data alone | any number of Weibulls, failures and running units, a box of any size in the set | `loss_whole` (by `loss_on_box` of MixtureHighestPeakHeight for the small boxes) | MixtureHighestPeakCells | that (a) loses more, a remark |
| "A box without an end in `a`" | The numbers that take the place of the planes, and that the bound holds with them | a Weibull | `endless_box` | MixtureHighestPeakHeight | |
| Theorem 6 (a), (b), (c) and its last sentence | No peak in a box: by the limits; by a slope that is not 0; by a second slope with some multiples of first slopes, above 0; both also divided by the weight | any function | `no_peak_limits`, `no_peak_slope`, `no_peak_curve` | MixtureHighestPeakNoPeak | |
| "How they are worked out" | What a row adds if one part moves; `R` is monotone in the ratio and in the weight; what a row adds if all moves, and what the weights take off; both terms are lowest at an end of the range | any `h` with two slopes | `one_part_moves`, `ratio_ways`, `second_term_floor`, `all_moves`, `share_term_floor` | MixtureHighestPeakNoPeak | which numbers and directions are good ones |
| Theorem 7 (a) | Boxes that cover `G`, each with a bound or without a peak: no peak is higher; none at all if none has a peak | any function | `no_peak_higher` | MixtureHighestPeakAnswer | |
| Theorem 7 (b) | With the ball of Theorem 16 of offsets_mixtures its one peak is the highest | any function | `highest_peak` | MixtureHighestPeakAnswer | |
| Theorem 7 (c) | With no stop all boxes are put aside after finitely many steps, with right, and no peak is higher than `V + ε` | two Weibulls, failures and running units, any closed bounded `G` with every `b > 0` | `finitely_many_steps`, `aside_right`, `one_size` | MixtureHighestPeakAnswer | |
| "The answer", `G` | `[0, 1] x G0 x G0` is closed and bounded and holds all peaks; one half of it is enough; (c) there with nothing else assumed | failures at two ages or more | `peaks_in_G`, `GG_compact`, `half_enough`, `answer_on_failures` | MixtureHighestPeakAnswer | |
| "What stops it", 1; "Next to a peak" | A climb that gains `ε` each time ends; the two sizes that are enough next to a peak | | `rises_end`, `next_to_peak` | MixtureHighestPeakAnswer | the numbers of boxes, which are estimates on the page too; what is said of degenerate points |

**How the statements differ from the page.**

- *Boxes in Theorem 7 (c).* The planes touch at the middle of a box and `μ` is the mixture's own values there (`bound`); the page leaves both open. "Halved so that all their sides shrink" is: the largest side in step `k` goes to 0. Boxes that do not meet `G` are not looked at; those that do may stick out of it.
- *Ranges.* The page's "ranges worked out" are any sets that hold the values on the box (`Holds`) and shrink to the value at a point with the box (`Shrinks`). The exact range is one (`exact_ranges`), and so is every range that is built up in steps from others, each number moving over its own range by itself (`built_ranges`).
  The direction for the second slope is the one in which `ℓ` curves up most in the middle of the box. The `λ` are 0, which is enough.
- *Slopes in Theorem 7 (c)* are along straight lines in `(w, b, c)`. The slopes along `a` and `b` are 0 exactly where those along `b` and `c` are (`slopes_ab`). Where all first slopes are 0 the second slope along a curve is the one along its tangent, so other curves give no other stops; this last remark (the chain rule) is not in Lean.
- *`highest_peak`* (Theorem 7 (b)) has coordinates that cover the whole space `E`. With the logit of the weight as a coordinate `E` leaves out the weights 0 and 1, which hold no peak.

**Left out as a whole:** the trial and all that a computer found; the estimate of the number of steep boxes; rounding; "What is not proven here".

**For other pages:** `above_tangent` (a floor from a second slope, MixtureHighestPeakEqual), `peak_curve` (first and second slope along a curve at a local maximum, MixtureHighestPeakNoPeak), `exact_ranges` and `built_ranges` (MixtureHighestPeakAnswer), `corner_highest` (MixtureHighestPeakHeight).

**Where the package uses it.** Nowhere so far: the package makes no claim that a mixture's fit is the highest peak. The program of the page is in `research/best_answer/mixture_highest_peak`.

**Tried against the package.** The log-likelihood `lik2`, written out in Python as it stands in Lean, less the sum of the log ages of the failures, against the logs of `df` and `sf` of a `MixtureModel` of two Weibulls with given parameters, on 199 random samples of 4 to 39 rows with counts, failures and running units: the largest relative
difference is 6e-16 (one more sample had a chance too small for a number in both). `bound` on 300 random samples and boxes of four sizes was never below `ℓ` at 60 places of the box; with half the size the loss fell to about a third. `slope1` and `slope2` agree with difference quotients to 1e-6.

**Found wrong on the page.** Nothing.
