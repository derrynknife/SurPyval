# offset_bounds.rst in Lean

Files `OffsetBounds*.lean`, on those of the first page and of offsets_mixtures. "Any row" is a failure at a known time, a unit still running
(also one whose time is before the offset), one found failed, and one that failed between two times, with counts above 0. The law is any law of
the first page (`Law`: a density with a strictly concave log), so the three of the page and others. A member is `(γ, (a, b))` with
`z = b log(x - γ) - a`: the `a` of Lean is minus that of the page, and the location is `m = a / b`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Proposition 1 | With `L > l` at two offsets, and between them where `ψ = v`, and a path in `R` to `θ*`, the bound on `ψ` is between `ψ(θ*)` and `v` | any space of members | `offset_bound_between` | OffsetBoundsFloors | |
| Proposition 1, "the same holds" | The same without the lower offset | any space of members | `offset_bound_between_far` | OffsetBoundsFloors | |
| Before and after Proposition 1 | `ψ(C)` is an interval; for the offset itself condition 1 at `v` is enough; `C` as a piece of the space of members is `C` as a piece of the set `R` | any row | `piece_interval`, `offset_bound_offset`, `piece_is_piece` | OffsetBoundsFloors, OffsetBoundsPast | |
| "One number is left" | With the standard value at `t`, the location or the shape held, `L` is convex in the number that is left; the time of a share is `t` exactly where the standard value at `t` is the share's, and it is after the offset | any row | `one_number_left`, `quantile_held` | OffsetBoundsRows | |
| Theorem 1 | A convex `f` with no second slope below `μ` on the disc and `\|g\| < μ r / 2` is at least `f(y₀) - \|g\|² / (2 μ)` everywhere | any convex set, in any number of dimensions | `floor_at_offset` | OffsetBoundsFloors | |
| After Theorem 1 | The least second slope of a matrix is at least `λ - ε`; a unit still running adds 0 or more | | `matrix_floor`, `running_left_out` | OffsetBoundsFloors, OffsetBoundsRows | |
| Theorem 2 | The floor on a cell of offsets, whatever `x` | any `f` as there | `floor_on_cell` | OffsetBoundsFloors | |
| After Theorem 2 | The two bounds of the last term; with that `T` the mixed slope at the middle is 0; the formulas for `F_ξξ`, `F_δξ` and `F_δδ`, row by row and for the terms in `N` | one row | `last_term`, `mixed_gone`, `row_slopes`, `count_slopes` | OffsetBoundsFloors, OffsetBoundsPast | How fast the floor comes up to the exact least ("it closes") |
| Lemma 1 | The floor under `L` at a far offset with the shape or the location held; both rise | any row | `far_shape_held`, `far_location_held`, `far_both_rise` | OffsetBoundsRows | |
| After Lemma 1 | `e^(-0.9)` and `e^(-1.38)` are above the two suprema of each of the three laws, whose densities fall from 0 on | | `far_numbers` | OffsetBoundsRows | The suprema themselves, to three digits |
| "A time that an offset can be past" | The standard value goes to minus infinity as the offset comes up to `t`; the upper bound holds with condition 2 asked for the offsets before `t` alone | any row | `past_limit`, `time_past` | OffsetBoundsPast | |
| Lemma 2 | The floor under `L` at the offsets within `ε` below `t`, whatever `b` | any row | `near_time_held` | OffsetBoundsRows | |
| Lemma 2, the number for `κ` | `1 + log σ - σ c₀ - log f₀(z + c₀)` will do for any `c₀` with `σ > 0` | | `near_time_number` | OffsetBoundsRows | |
| After Lemma 2 | The floor goes to infinity as `ε` goes to 0 | any row | `near_time_grows` | OffsetBoundsRows | |
| Lemma 3 (a) | The slopes of `log P`, its second derivatives, as means and variance as well, and each is 0 or more | any law; for the means one whose log density has a continuous second derivative | `pair_slopes`, `pair_bends`, `pair_bends_nonneg`, `pair_mean_slope`, `pair_bend_mean` | OffsetBoundsPairs | |
| Lemma 3 (b) | Which way `p₁`, `p₂` and `e` go with `z` and with `D` | any law | `pair_ways_z`, `pair_ways_D` | OffsetBoundsPairs | |
| Lemma 3 (c) | `s₂ ≤ e ≤ s₁`, and `k_zz` between `min u - (s₁ - s₂)² / 4` and `max u` | as for (a) | `pair_between`, `pair_close` | OffsetBoundsPairs | |
| After Lemma 3 | The second derivative of `log P` along a way, and for two ways at once; the distance between two times and its derivatives in both coordinates; `log P` of a Weibull and a LogLogistic | | `pair_way`, `pair_distance`, `pair_log_forms`, `pair_two_ways`, `far_distance` | OffsetBoundsPairs, OffsetBoundsPast | |
| Theorem 3 | Straight lines of places on the stretches of `q`, with `L ≤ l` along them, give a path in `R` to every member of `R` at the offset of the other end | any row | `path_to_end` | OffsetBoundsPath | |
| After Theorem 3 | The ceiling on a cell; a unit still running that the offset passes is put at its most | | `ceiling_on_cell`, `running_most` | OffsetBoundsPath, OffsetBoundsPast | How far the end is moved, and the `10^(-7)` |
| "An end that no member reaches" | In `(s, A, β)` `L` at `s > 0` is that of the member, and it is continuous at `s = 0` | any row | `far_is_member`, `far_continuous` | OffsetBoundsPath | |
| Proposition 2 (a) | On `C` the offset has no lower bound, and `b` and `m` have no upper bound | any row | `far_end_no_bound` | OffsetBoundsPath | |
| Proposition 2 (b) | On `C` `ψ` comes as near as one likes to its value at a place of the limit with `L ≤ l`, so the bound is between that and `v`; for the standard value at `t` and for the time of a share | any row | `far_end_value`, `far_end_std`, `far_end_quantile` | OffsetBoundsPath | |

Left out as a whole: "What the code does" (ranges, rounding, the drawing of the edge, what is left to the searches); that the convexity is strict,
which no proof here uses; and that `R` need not be in one piece, which is a remark.

**How the statements differ from the page.** Theorem 1 is for any number of dimensions. In Theorem 2 the last term is any number that is no less
than `-F_δ δ - β δ² / 2` on the cell, and in Lemmas 1 and 2 the suprema and the minimum are any number on the right side of them. In Theorem 3 the order of the
`q` is not needed. In Proposition 2 the path need not go one way in `s`: it is cut at the first place with `s = 0`. In (b) the place with `L < l` need
have nothing to do with the path. The `ψ` of `far_end_value` need only agree with
the quantity near the limit: where `C` has offsets past `t` the standard value at `t` has no meaning there (Lean's `log` of a negative number is one of its size), so take
`ψ = v` at those offsets; `time_past` gives `ψ ≤ v` at the others. A quantity is taken upwards; for a lower bound it is taken with a minus, as on the page.

**Tried against the package.** `loss` and `farLoss`, written out in Python with 40 digits as they stand in Lean, for the three laws and all four kinds
of row on 36 random samples: `L` and `L` in the far coordinate differ by 1e-37; `L` with a standard value held against the value of `_floor` at the
middle of 432 cells in the two charts: 8e-14. (Against the sums of the logs of `df`, `sf` and `ff` at 272 random parameters: 7e-5 of the value at most,
where a difference of two chances loses its digits.) On those cells `L` was never below the floor of the package (12 places on each) nor, along a line of places, above its ceiling (9 on
each). `next_to` was never above the floor of Lemma 2, and below it by 0.02 at most; `L` was above it at 1,080 places. Where `furthest` stops, Lemma 1 is past the level. `k_zz`, `k_zD` and `k_DD` against
difference quotients at 600 pairs: 7e-14; and `e`, `p₂` and the three are in the ranges of `_offset_twos.terms` each time. Proposition 2 (b): the likelihood-ratio bounds
on a LogNormal survival with an offset, for six samples whose region goes on to the limit: each of the 12 is as far out as the end for a normal law of the times themselves
or further, and equal to it to the 8 digits printed in the 2 where the region is widest there.

**Found wrong on the page.** Nothing.
