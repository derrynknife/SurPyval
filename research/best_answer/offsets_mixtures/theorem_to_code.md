# From the theorems to the code

The page is `docs/proofs/offsets_mixtures.rst`. Modules are under
`surpyval/univariate/parametric/`, `fitters/` for short, unless a path says more.

| Theorem and bound | Code | What could differ |
|---|---|---|
| 1, known offset | `fitters/offset_proof.seen_from` | units last seen by the offset are left out |
| 1, hazard ratio | `fitters/hazard_ratio_proof.coordinates_with_ratio` | windows of a Normal or LogNormal are not covered |
| 2 (b), the best offset is the first failure | `fitters/offset_proof.rises_to_the_first` | which rows: each family has its own |
| 2a, `3/2 (E1 - E2)` times the way | `fitters/offset_exponential.on_an_age`, slopes in `_slopes` | which end of `E1`, `E2`; the side of `m` |
| 3, `P(s)` for a unit | `fitters/offset_formula._height_at(gamma=False)` | the count `N` and the constant are added in `formula_peak` (`per`, `ceiling`) |
| 4 (a), the end next to the first age | `_falls_to_the_first`; `_end` asks `f < 1/3` | the sign of the least `c'` |
| 4 (b), `K` and `K'` | `_Slope.at`, `_Slope.bend` (`gamma=False`) | factors 3/2 and 1/2 |
| 4, the height at a peak | `_above` | times the whole stretch, not half of it |
| 5, no limit | `fitters/no_ceiling.offset_has_no_ceiling` | a unit known to have failed by the first failure |
| 8, `f`, `m`, `k`, `B1`, `B2` | `fitters/offset_cells._Middle` (`start`, `slope`), `_within` (`least`, `mixed`, `bend`) | `least` is by rows of the 2 x 2 matrix, below its least eigenvalue |
| 8, ranges of `y`, `y'`, `y''` | `_Far.ages`, `_Near.ages`, `_Corner.ages` | which end of a cell; `r (1 - r)` across a half |
| 8, a row's first and second derivative | `_KINDS`, `_Rows.first`, `_Rows.bend` | signs: `bend` is minus the second |
| 9, a passed unit | `_as_it_passes` | `p` from the least `b` and scale; `rise` only upwards, and infinite for `p < 1` |
| 10, the corner | `fitters/offset_profile._corner_rises` | `n1` and `R` are counts of units |
| 11, all turns | `_covered`, `_turns` | signs at the ends of a cell of the second kind |
| 11, the ceiling | `highest_peak` (`above`), `_below`, less `_least` | the log of the unit and of the hazard ratio (`rest`) |
| Gamma, `J`, `J'`, the end | `fitters/offset_formula._Slope` (`gamma=True`), `_end` | `f / 4` for both conditions |
| Gamma, a peak in sight | `_sighted`, `a_peak_is_in_sight` | two signs show that there is one, not how many |
| 12 (a), `D` and `D''` | `_mixture_proof._Terms.at`, `bend`, `beyond`; `_most` | the second term is taken off |
| 12 (b), the ends | `_none_at_an_end`, `_Terms.at_an_end` | which rows tend to 1 at each end |
| 14, no limit | `fitters/no_ceiling.mixture_has_no_ceiling` | an exact failure is needed |
| 16, `g`, `K`, `r` | `_mixture_peak._short_by`; the constants in `_bounds` | rounding is allowed for, not bounded |
| 17, a law through every failure | `surpyval/univariate/regression/distributional/_ways_out.refuse_tightening` | |
| 18 (a), (c) | `surpyval/univariate/regression/distributional/_by_univariate.best_at_one`, `_short_in_each` | `w = n F / S`; held coefficients have to be 0 |
| Rounding | `surpyval/utils/enclosures.py` | |
