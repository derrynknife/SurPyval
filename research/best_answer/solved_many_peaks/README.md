# The best answer where there are several peaks

For `docs/proofs/solved_many_peaks.rst`. Nothing in the proofs rests on these.

- `solver.py`: the method. `solve(law, data)` for a Weibull, Gumbel or
  GumbelLEV on any rows in any windows.
- `examples.py`: the table of the page.
- `samples.py`, `compare.py`: random data, and the method beside the fit that
  the package has.
- `theorem_to_code.md`: for a reader.

## Beside the present fit

One thread; milliseconds, half of the samples / nine in ten / the most. "The
fit" is `Weibull.fit` with its search and its proof. The seeds were fixed
before.

| data (`compare.py`) | sets | with 2 peaks or more | the method | the fit | looks | the fit says |
|---|---|---|---|---|---|---|
| `windows 10`: failures, intervals, windows | 90 | 0 | 326 / 512 / 773 | 173 / 285 / 477 | 62 | verified |
| `windows 40` | 90 | 0 | 252 / 458 / 663 | 151 / 302 / 543 | 67 | verified |
| `windows 200` | 60 | 0 | 372 / 625 / 858 | 58 / 136 / 1487 | 74 | not proven |
| `windows 2000` (alone) | 15 | 0 | 4820 / 7369 / 10046 | 115 / 226 / 272 | 92 | not proven |
| `windows 20000`, two sets (alone) | 2 | 0 | 53 s, 57 s | 252, 486 | | |
| `groups 5`: 10 rows, looked at once | 90 | 3 | 370 / 589 / 1690 | 270 / 461 / 2434 | 65 | verified |
| `groups 20`: 40 rows | 60 | 0 | 314 / 529 / 853 | 194 / 358 / 442 | 57 | verified |
| `three`: like Theorem 7 | 60 | 60 | 465 / 801 / 1097 | 284 / 624 / 805 | 129 | verified |
| `scales`: like Theorem 8, 2 to 6 scales | 60 | 55 | 471 / 755 / 1650 | 605 / 1990 / 3353 | 263 | verified |

(The runs not marked "alone" shared the machine with three others, so their
times are high by about 1.5 to 2; the two columns were measured side by side.
The looks are the middle ones. Of `windows 10`, `40`, `200`, `2000` and
`groups 5`, 12, 11, 6, 1 and 6 sets have no best answer; the times are of the
others.)

*Where the time goes* (40 rows, alone, 217 ms): the ceilings 118, the proof of
the place 54, the lower end of H 20, the values on the grid 13, the ends 11. A
call of a ceiling takes 10 to 20 ms however few the pieces are, so rounds cost
and pieces do not, up to some 200 rows. Beyond that the time grows with the
rows, about 2.5 ms a row.

The present fit makes the same proof, up to a limit of the work (some 200
rows). So the method does not beat it where that proof is made and there is one
peak. It is faster on data with peaks on many scales, and it has an answer that
is proven where the fit has none.

## What the samples found

- H in plain numbers can be above the ceilings (two of 40 sets of `scales`):
  the best piece was dropped. H is a proven lower end now.
- Where the best rate is 0 the package's ceilings, made in the log of the
  rate, do not close in: Lemma 3.
- The curvature in the rate, bounded as in Theorem 10b of the counting page,
  can stay below 0 on any piece: Lemma 4. In the package's own proof its two
  parts turn "not proven" into "verified" for 2 of 150 Weibulls on 10 rows in
  windows, and change no other label.
- Not settled: ages over more than some 100 orders of ten, where a hazard
  leaves the range of the numbers.

In all of these the value was never below the fit's by more than the margin of
1e-6, and never above it by more than 1e-7. Where the fit says "no finite maximum"
the method says that no member is above the limit.
