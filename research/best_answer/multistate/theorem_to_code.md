# From the theorems to the code

The page is `docs/proofs/multistate.rst`. Lines are those of the commit that
last changed this file. "CRP" is `surpyval/utils/constant_rates_proof.py`,
"MCR" `surpyval/multistate/_constant_rates.py`, "TW"
`surpyval/multistate/_two_way_proof.py`, "ILL"
`surpyval/multistate/_illness_proof.py`, "UT"
`surpyval/multistate/_unknown_times_proof.py`, "TR"
`surpyval/multistate/_truncated_times_proof.py`, "AL" and "SR" `_alone.py` and
`_shape_ratio_proof.py` in `surpyval/univariate/competing_risks/`.

| Theorem, line | Code | What could differ |
|---|---|---|
| Lemma 1, mean and variance | CRP `_window` (126); UT `_cut_off` (67); ILL `_moments` (100) | series for small `y`; the sign of `kappa` (UT and ILL read from the end at which the exponential is highest) |
| Lemma 1 (b), `w^2 / 12` | UT 24ths in `shortfall` (99); ILL 24ths in `_at_middle` (131) | a half from Taylor's formula: `1/24`, not `1/12`; the number of units (`d.n`, `d.ab`) |
| Lemma 2, `sum D (r - log(1 + r))` | CRP `split_shortfall` (155), `off`; UT `gap_of` (204) | `off = pi / p - 1`, not `p / pi - 1`; weights `left` |
| 1, `sum n T > 0` | CRP `has_maximum` (300) | rows with `n = 0` |
| 2, ceiling on `g` | CRP `split_shortfall`: `slope`, `curve` | `T` summed with weights, windows' `T` in it |
| 3, slope and second derivative | CRP `slope_and_information` (222) | `mean` with `T` in it; `var` without |
| 4, safe directions | CRP `rising_direction` (343) | which rows give which condition: `late`, `fresh`, `at_0`; the exact check `_exactly` (436) |
| 4, moves never seen left out | MCR `_masked(..., seen=True)` (194) | a move seen for no unit has the rate 0 |
| 5, gaps as rows | MCR `GapRows` (127), `gap_of` (497) | a move over a gap is a window of the gap's width with `T = 0`; at a known time `T` is the gap |
| 6, shares | MCR `observed_shares` (535), `shares_gap` (562), `gap_lengths` (255) | groups: length, covariates, periods |
| 7, seen at a later visit | MCR `seen_later` (341) | "later": `ends`, not `first_rows`; both ends with periods or known times |
| 8, seen only at first visits | MCR `unseen_state` (372) | the last period; `_reach` without the state |
| 9 (b), shares below 1 | MCR `_two_way_shares` (287) | none if a state starts no gap: 10 then |
| 10 (a), B | TW `has_maximum` (272), `limit` | counts of the state at the *end* of a gap |
| 10 (b), `c > 0` | TW `_agreement` (321) | in whole numbers, times `N1 N2` |
| 10 (c) | TW `has_maximum`, `share in (0, 1)` | |
| 12, tangent and chord | TW `ceilings` (168) | the tangent is at the middle and read at the ends; `F` at the ends |
| 12, highest over the share | TW `_over_shares` (121) | tangents drawn out to 0 and 1 |
| 13 | TW `has_maximum`, `c`, `late`, `beyond`; `_all_below` (338) | `c` at both ends of the range of the share |
| 15 | ILL `_at_middle` (131) | each remainder times the number of units (`d.ab`, `each`); `low` is `g` at the lowest rates, `high` at the highest |
| 16 | ILL `_at_corners` (198) | which corner; `mixed` for the two orders |
| 17 (a), `B` and `T` | UT `times_of` (159) | an interval's start for the time before it, its end for the least time after it; a unit of which no more was seen |
| 17 (d) | UT `shortfall` (99) | `turn` is 1 and -1; half widths add |
| 18, `D - N`, `T`, `I` | TR `reached_of` (106), `_log_chance` (81), `gap_of` (145) | `N` taken off once for each move on the way |
| 19 | AL `every_cause_alone` (382), `alone_is_enough` (363) | another cause's window: running at its start |
| 20 | AL `proven_none` (154) | another cause's window: at its *end* (2), at its start, strictly before (1) |
| 21, 22 | SR `Likelihood._bounded` (394), `_in_windows` (294) | the pivot is the start with the lower ratio and the end with the upper; ratios are turned over for the second cause |
| 22, multipliers | SR `_highest` (487) | the sign of a wall; `nu` below 0 lets it go |
| 23 | SR `_least_information` (633) | `small / high` below, `large / low` above; the factor 2 for two laws; `R` in `d` |
| 23, outside the box | SR `_over_every_ratio` (870) | all `2 d` half spaces |
| 24 | `multistate/_mirrored.py` (22) | logits against another base |
| 25 | AL `together` (230) | an entry by the start of the support is none; a window from the start for one law need not be so for another |
| after 25, near a limit | AL `at_a_limit` (282) | causes not known, late entries, windows without an end |

The answers of `maximum_exists` and `maximum_check()`, with the theorem that
each names, are in `surpyval/multistate/_answers.py`.
