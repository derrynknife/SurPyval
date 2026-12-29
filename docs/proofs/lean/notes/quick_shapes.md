# quick_shapes.rst in Lean

Read: READY at ffa824eef

The data, the likelihood and the families are those of `LargerFamilies*` (see `larger_families.md`). `Region M rows h` is the page's `R`: the members `g` of
the family `M` with a log-likelihood of `h` or more, for any number `h`. `alive g t` and `failed g t` are the chances to be alive at `t` and to have failed by `t`
(`t` is the log of the age).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Theorem 1 | If no member's log-likelihood is above `C` on the rows and one more unit of the weight `m`, still running at `t`, every member that the level allows has `log S(t) ≤ (C - h) / m`; and so with "found failed at" and `log F`. | every kind of row, any weights | `families_alive_le`, `families_failed_le`; where `C` is no more than is needed: `families_alive_end`, `families_failed_end` | `QuickShapesBounds` | Nothing (Of any set of laws. The numbers `C` are Theorems 6 and 11 of larger_families.rst, which are for any weights above 0) |
| Theorem 2 | With the members in parts and an `m_j ≥ 0` for each, for which no member of the part has `ℓ + m_j ψ ≥ h + m_j T`, none that the level allows has `ψ ≥ T`. | the same | `families_in_parts`; with a number `C_j` for each part `families_alive_lt`, `families_failed_lt`; the small shapes as a part `ggamma_small_part`, `expow_small_part` | `QuickShapesBounds` | Nothing (The parts need not be finitely many) |
| Theorem 3 | Where a power law `P` that stops at an age is at the level or above and another is above it, members that the level allows have a chance at `t` as near to `P`'s as one likes. | every kind of row, any weights | `ggamma_end_at_power`, `ggamma_end_at_pareto` (the reversed ages), `expow_end_at_power`; for any family `families_end_at_power`, `families_end_near`; the log-likelihood on the line between two power laws `power_line` | `QuickShapesFamilies`, `QuickShapesEnds` | Nothing. |
| Theorem 4 | If no member that the level allows has `S(t) ≥ 1 - p`, the age by which the share `p` has failed is before `t` in all; if none has `F(t) ≥ p`, after it. | the same | `families_quantile_lt`, `families_quantile_gt`; that there is one such age `families_quantile` | `QuickShapesBounds` | Nothing. |
| Theorem 5 | Every value of `S(t)`, and of a quantile, between those of two members with one shape that the level allows is that of a member it allows; and so between `P` and the best power law in Theorem 3. | the same | `families_no_gap`, `families_no_gap_quantile`; `ggamma_end_no_gap`, `ggamma_end_no_gap_pareto`, `expow_end_no_gap` and the same names with `_quantile` | `QuickShapesBounds`, `QuickShapesFamilies` | Nothing (Said of the values strictly between the two laws', and of `F(t)`, or `S(t)` for the Pareto laws: the one is 1 less the other) |

Theorem 3 on the page is of "the best power law"; Lean asks only for one above the level. "Possible" (`PossibleD`) is said of both laws, as Lean's log of 0 is 0.

What rests on the program: that its numbers `C_j` are right (its best points, the slopes and the rounding), and that the parts cover the shapes.

For other pages: `families_quantile`, `failed_strictMono`, `power_line` (the power laws' log-likelihood is concave in the rate and the rate times the end), and
`families_no_gap`, which is of any family with strictly log-concave laws that is closed under moving and stretching.
