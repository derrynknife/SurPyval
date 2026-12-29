# `general_prover.rst` in Lean

The files are `GeneralProver….lean`. `L : (ι → ℝ) → EReal` is the formula, a number, infinity or minus infinity at every point. A range (`Span`) has two ends in `[-∞, ∞]`; it is *bounded* (`Bounded`, `Ends`) if both are numbers. `Works X strict turn L V D H` are the rules by which the code goes through a formula over the box `X`: they give a range `V` of
the value, `D i` of the slopes and `H i j` of the second derivatives. Each rule asks only that the new range *holds* what the rule gives, so ranges that rounding has made wider meet it too. `none` is the slope in a parameter that a part does not depend on; any other range holds a number other than 0, as rounding widens each one that would be 0 alone.

There is a rule for a parameter (or a straight line in the parameters, for the turned ones), a constant, a sum, a product, a function of one part, a function of two parts, the log of a sum of exponentials, and the overlap of two ranges.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemmas 1, 2 | How far a range is widened for rounding. | | | | Rounding is not in Lean. The rules hold for any wider ranges. |
| Lemma 3, that a function meets the rules | On a range the function moves as the range of its slopes says, and is smooth where that is bounded. | Any range of the argument | `exp_known`, `log_known`, `log1mexp_known`, `softplus_known`, `square_known`, `inverse_known`, `expRatio_known`; the power `power_known`; the log of a sum of exponentials `rises_rows`, `tame_rows`. `log(1 + t)` and `e^t - 1` are a sum and one of these | `Functions`, `Power`, `Shares`, `Rows` | `log Φ`, `log Γ`, `log(1 + t) / t`, the incomplete gamma and beta functions, `log(Φ(b) - Φ(a))`. No fit's search by boxes uses them. `known_inside` says what is left to show for each. `(1 - e^-t) / t` is done for ranges with two ends |
| Lemma 3, where the derivatives rise and fall | So their values at the two ends are enough. | | `log1mexp_falls`, `softplus_rises` | `Functions` | the other functions; the value at a single number (series, and what is left out of them) |
| Lemma 4 | The incomplete gamma and beta functions. | | | | all of it; no fit's search by boxes uses them |
| Theorem 1, the value | The range holds the value at every point of the box. | Any formula of the rules | `ranges_hold_value` | `Ranges` | |
| Theorem 1, the slopes | A range holds the slope wherever there is one. | The same; from inside the box along a parameter in which it has a width, or wherever the range is bounded | `slope_there`, `smooth_there`, `slope_at_point` | `Ranges`, `Smooth`, `Boxes` | a slope along a parameter in which the box has no width, where the range has one end only |
| Theorem 1, the second derivatives | The same. | Where the ranges of the slopes and of the second derivatives are bounded | `smooth_there` | `Smooth` | where they are not |
| Lemma 5 (a) | With bounded slopes the formula is the same infinity throughout, or a number next to every point of the box, continuous, with slopes that the ranges hold; with bounded second derivatives these have slopes themselves. | Any formula of the rules, an overlap counting as bounded only where both ranges are | `smooth_there`, on `tame_sum`, `tame_mul`, `tame_through`, `tame_two`, `tame_rows`, `fine₂_both` | `Smooth`, `Tame`, `Two`, `Rows` | the second derivatives of a power whose base reaches 0, with an exponent of at least 2, in the turned parameters |
| Lemma 5 (b) | Where a slope's range is above 0 going up adds at least its lower end times the way. | Any formula of the rules | `slopes_say` (the claim), `slope_up`, `slope_down` | `Ranges`, on `Spans`, `Shares` | |
| Theorem 2 | The three ceilings of a box. | | `ranges_hold_value`; `slope_ceiling`, `second_ceiling`; `bend_ceiling`, `third_ceiling`; how `m` is found: `largest_bend` | `Peak`, `Boxes` | the third is shown where the slopes' ranges are bounded too |
| Theorem 3 | The gap in the peak's box, one highest point, how near it is, a local maximum and the only one. | | `peak_gap`, `peak_one`, `peak_near`, `peak_local`, `peak_only_local`; that the ranges in the turned parameters give what it asks: `peak_from_ranges`, `falls_to_end` | `Peak`, `Turned`, `Boxes` | |
| Theorem 4 | The boxes cover the region. | Any formula for which each step may be taken | `covered`, `covered_outside`; that a step may be taken: `closed_by_slope`, `face_up`, `face_down` | `Division`, `Boxes` | |
| Theorem 5 | What "proven", "higher", "only one" and "exists" state. | With what the author of the model's proof has to show | `proven_states`, `higher_states`, `only_one_states`, `exists_states`, `exists_continuous_states` | `Division` | |
| Theorem 6 | What "local maximum" states. | | the theorems of Theorem 3 | `Peak` | |
| Theorem 7 | No level point, a Newton step, at most one, exactly one; the count when the division has ended; which are peaks. | Boxes with a width in every parameter, bounded ranges | `no_level`, `newton_holds`, `at_most_one`, `exactly_one`, `all_found`, `level_is_peak`, `level_no_peak`, `peak_is_level` | `Levels` | |
| Theorem 8 | Peaks, pits and saddles balance. | One parameter | `peaks_less_pits` | `Balance` | more than one parameter: it needs the degree of Brouwer, which Mathlib does not have. The code uses it only as a check on a count, and no fit uses the count |

For Theorem 7, 3 no theorem of Brouwer is needed: `x ↦ x - Y ∇L(x)` brings any two points of the box closer together, in the norm of the box.

`share_divides`: the one overlap in a fit's proof, the share of the repair models. Both ways to it divide by an age that is at least the gap between two events, and the ranges of the derivatives of `1 / u` are bounded on such a range.

## Tried against the package

`research/lean/tries/box_rules.py`: 6,000 random formulas of the rules' operations, over random boxes, some of whose ends are 0 or the ends of a domain. At 46,580 pairs of points that differ in one parameter the values, worked out with 60 digits and the page's conventions, are in the code's ranges, and move as the code's ranges of the slopes say (`slopes_say`).

## Found

- **Lemma 5 (a) was false where a power has a base that goes below 0 outside the box.** The page took the power of a negative number for infinity, and said that the likelihood is infinite there. Inside a further function it need not be: `exp(-(x - 1)^1)` over the box from 1 to 2 has a slope below 0, and to the left of 1 it was 0 and not
  higher. No answer of the code was wrong, as over a box that reaches such numbers the code gives the power every value and every slope. The page now takes `t^p` for `-|t|^p` there, and the lemma holds.
- **Lemma 5 (a) was false for the overlap of two ranges**, which can be bounded though neither is. The page now asks for both.
- The page's Theorem 2 gives the third ceiling also where only the second derivatives are bounded. In Lean the slopes' ranges are asked to be bounded too.
