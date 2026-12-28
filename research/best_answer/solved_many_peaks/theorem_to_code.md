# From the page to the code

`docs/proofs/solved_many_peaks.rst` beside the package. `S` is
`surpyval/univariate/parametric/fitters/_solved_peaks.py`, `C` is
`_curve_ceiling.py` there, `N` is `_curve_count.py` and `O` is `_one_curve.py`.
The parts of `C` and `O` that only this method uses are behind the mark
`by_rows` of the curve (`S.solvable` sets it; a fit without the option has a
curve without it).

| Page | Where | What could differ |
| --- | --- | --- |
| (D) | `S.solvable`, `S._the_limit`, and what refuses the data before | an exact failure at the start of its window: `None`, so the fit is refused |
| Lemma 1, Lemma 2 | not in the code | its ceilings are `C._along`, 10a, with Lemma 4; the remark after Lemma 4 says why Theorem 1 holds for them |
| Lemma 5, small b | `C.ceiling_to` | three rates held, the best at the end and two smaller; the rows left out |
| Lemma 5, large b | `C.ceiling_from` | (b) for no exact failure, (c) for some, in plain numbers with a margin |
| Lemma 3, the slope | `S._next_to_no_rate`, `slope`, and `O._rises_from_none` | `S._rests` are the stretches of E_a; in units of the longest of E_a and E_v, and then of the longest of all |
| Lemma 3, `mu` | `bend` there | `E2.lo` under `chi`, `E1` upper; only where every failure's window ends |
| Lemma 3, `B^inf` | `S._Pieces.limit` | its rounding is added |
| Lemma 4 (a) | `C._bend_by_rows` | exact: `given` alone; the last form only for a range in a window without an end |
| Lemma 4 (b) | `C._better_far_on` | each x four times the last; the slope at x by its value at the middle and its drift along the line |
| H | `S._surely`, and `max(..., known)` | the lower end of the value, by outward rounding; the best limit less its rounding |
| the first pieces | `S._tops`, `edges_about` | a matter of speed only |
| rule 2, U < H | `left = kept[2] >= H` | a piece with U <= H + eps is not cut again, but kept for Theorem 3 if U >= H |
| rule 3, the ends | the loop over `ends` | they are settled before the pieces, with the first H; H only rises |
| rule 4 | `done = U <= H + within` | cut into 2 to 12 parts |
| Theorem 3 (a) | `S._places`, `S._on_a_stretch` | the hull of the pieces with U >= H |
| Theorem 3 (b) | `S._on_a_stretch`, `c`, `far` | `c` the least over 16 parts; the slope at the best place, both ends of its range |
| Theorem 4 | not in the code | `N.count` does it (`model.solution.count_optima()`) |

`_on_a_stretch` leaves out a part by its slope alone (no 0 in its range) or by
its ceiling. A part with a best shape has both 0 in the range and U >= H.

A stop at the limit of work gives the highest ceiling of all pieces of the last
round less H as the gap: every shape is in one of them or beyond an end.
