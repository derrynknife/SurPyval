# The solved Gompertz: the page beside the code

Page: `docs/proofs/solved_gompertz.rst`. Code: `fitters/solved_peaks.py` (S) and
`fitters/_curve_ceiling.py` (C).

| The page | The code | What could differ |
| --- | --- | --- |
| The rows, every window from the age 0 | S `_rows`, `solvable` | `tl` and `start` are put to 0; the curve and the limit read the same rows |
| (D): no exact failure at its own start | S `solvable` (`None`, so the option is refused) | |
| (D): one age explains every row | S `_the_limit` (`settled(rows) is False`: `None`); the fit has refused before | |
| The best limit | S `_the_limit`, `windowed_gompertz.limit_of` | as before this change |
| R = 0: nothing to look at | S `solve` (`explained`) | Gompertz only, no exact failure |
| Pieces on one side of 0 | S `_Sides.over`, `.slopes`: a piece with `hi <= 0` goes to `C.side_of(curve, -1)` with the ends `-hi, -lo` | 0 is an edge (`_edges_across`), and is put among the parts in `_on_a_stretch`; the slope changes its sign, the bend does not |
| Lemma 1 (b): a ceiling for a piece | C `over_strips` | as `prove` has used it for a Gompertz; the ages turned round for `sign = -1` |
| Lemma 1 (d), Lemma 3 of the first page | S `_next_to_no_rate`, `_rests` | `_rests`: the end where the integrand is the largest is the range's end for `b < 0` |
| `E_1`, large b | C `ceiling_from` | as before |
| Lemma 2, rows of I | C `_falling`, `inside` | as before; infinite as long as `B d < 1` for an exact failure |
| Lemma 2, F and H for an age c | C `_falling(age=c)`, `_most_of_all` | F: `opens >= c`; H: `opens <= c`; the factor `e^{B (c - l)}` cut at `e^600`, which can only raise the ceiling |
| The least of a few c | S `_from_below` | the first start (C as before) and up to six starts of F, the last always |
| The method | S `_narrowed` | the ends start at -8 and 8, or at twice the highest place where that is no limit's |
| Theorem 2, the place and its error | S `_places`, `_on_a_stretch` | shares of `b` are shares of max(abs(b), 1) here (`_Sides.unit`) |

`ceilings.py`: values and slopes against their bounds; `entry_or_never.py`: rows
for which the limit R is there; `beside_the_search.py`: against the fit without
the option. The scripts look for mistakes. Nothing rests on them.
