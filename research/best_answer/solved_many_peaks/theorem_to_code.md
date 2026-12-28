# From the page to the script

`docs/proofs/solved_many_peaks.rst` beside `solver.py`. `C` is
`surpyval/univariate/parametric/fitters/_curve_ceiling.py`, `N` is
`_curve_count.py` there.

| Page | Where | What could differ |
| --- | --- | --- |
| (D), and "the rows decide it" | `curve_of`, `settled`, `best_limit` | an exact failure at the start of its window: `curve_of` gives `None` |
| Lemma 1 | not in the script | its ceilings are `C._along`, 10a, with Lemma 4; the remark after Lemma 4 says why Theorem 1 holds for them |
| Lemma 2 | not in the script | it is for the count of the looks |
| Lemma 5, small b | `C.ceiling_to` | the rate is the best at the end, not that of the limit |
| Lemma 5, large b | `C.ceiling_from` | (b) for no exact failure, (c) for some; the script never uses (c) for none |
| Lemma 3, `g` | `_next_to_no_rate`, `slope` | upper ends; E_0 is in it; units of the longest stretch |
| Lemma 3, `mu` | `bend` there | `E2.lo` under `chi`, `E1` upper; only where every failure's window ends (`shut`) |
| Lemma 3, `B^inf` | `top_0` | its rounding is added |
| Lemma 4 (a) | `_bend_by_rows` | exact: `given` alone; the last form only for a range in a window without an end |
| Lemma 4 (b) | `_better` | the sizes are those over the whole strip |
| H | `_surely`, and `max(..., beaten)` | the lower end of the value, by outward rounding |
| the first pieces | `_tops`, `edges_about` | a matter of speed only |
| rule 2, U < H | `keep = kept[2] >= H` | a piece with U <= H + eps is not cut again, but kept for Theorem 3 if U >= H |
| rule 3, the ends | the loop over `ends` | they are settled before the pieces, with the first H; H only rises |
| rule 4 | `done = U <= H + eps` | cut into 2 to 12 parts |
| Theorem 3 (a) | `_where`, `_one` | the hull of the pieces with U >= H |
| Theorem 3 (b) | `_one`, `c`, `far` | `c` the least over 16 parts; the slope at the best place, both ends of its range |
| Theorem 4 | not in the script | `N.count` does it |

`_one` leaves out a part by its slope alone (no 0 in its range) or by its
ceiling. A part with a best shape has both 0 in the range and U >= H.
