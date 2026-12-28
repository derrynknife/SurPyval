# The best answer where there are several peaks

For `docs/proofs/solved_many_peaks.rst`. Nothing in the proofs rests on these.

- The method is `fit(..., solve=True)`:
  `surpyval/univariate/parametric/fitters/_solved_peaks.py`.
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
| `windows 10`: failures, intervals, windows | 90 | 0 | 206 / 254 / 349 | 91 / 114 / 207 | 62 | verified |
| `windows 40` | 90 | 0 | 315 / 442 / 602 | 173 / 229 / 325 | 67 | verified |
| `windows 200` | 60 | 0 | 479 / 800 / 1086 | 64 / 146 / 935 | 74 | not proven |
| `groups 5`: 10 rows, looked at once | 90 | 3 | 455 / 557 / 756 | 230 / 334 / 2169 | 60 | verified |
| `groups 20`: 40 rows | 60 | 0 | 574 / 716 / 791 | 293 / 374 / 511 | 57 | verified |
| `three`: like Theorem 7 | 60 | 60 | 324 / 356 / 590 | 212 / 250 / 341 | 132 | verified |
| `scales`: like Theorem 8, 2 to 6 scales | 60 | 55 | 383 / 538 / 867 | 391 / 1018 / 2440 | 264 | verified |

(The machine was shared with three other programs; the two columns were
measured side by side. The looks are the middle ones. Of `windows 10`, `40`,
`200` and `groups 5`, 12, 11, 6 and 6 sets have no member above the best limit;
the times are of the others.) Alone, one set each: 2,000 different rows 3.9 s,
10,000 rows 23 s, where the search takes 0.1 to 0.2 s. 20,000 rows end at the
limit of work, after some 30 s, with a gap of 2e-5.

A call of a ceiling takes 10 to 20 ms however few the pieces are, so rounds
cost and pieces do not, up to some 200 rows. Beyond that the time grows with
the rows, about 2 ms a row.

The fit without the option makes a proof too, up to a limit of the work (some
200 rows). So the method does not beat it where that proof is made and there is
one peak. It is faster on data with peaks on many scales, and it has an answer
that is proven where the fit has none.

## What the samples found

- H in plain numbers can be above the ceilings (two of 40 sets of `scales`):
  the best piece was dropped. H is a proven lower end now.
- Where the best rate is 0 the package's ceilings, made in the log of the
  rate, do not close in: Lemma 3.
- The curvature in the rate, bounded as in Theorem 10b of the counting page,
  can stay below 0 on any piece: Lemma 4. In the package's own proof its two
  parts turn "not proven" into "verified" for 2 of 150 Weibulls on 10 rows in
  windows, and change no other label.
- Far out in the shapes a range is all but the whole of its window, and the
  slope at a rate of 0 is lost in the digits: the form after Lemma 3. The
  likelihood can be all but level in the rate there: Lemma 4 (b).
- With log-likelihoods of 1e8 and more, or ages 1e-9 of each other apart, the
  digits do not reach to 1e-6: "not proven".

In all of these the value was never below the fit's by more than the margin of
1e-6, and never above it by more than 1e-7. Where the fit says "no finite maximum"
the method says that no member is above the limit.
