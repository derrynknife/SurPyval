# Counting the peaks of one likelihood

`docs/proofs/counting_peaks.rst` has the theorems. `count_peaks.py` counts the
peaks of a Gompertz or a Weibull on failures and running units, with late
entry and with a right truncation of its own for each failure, and proves the
count (Theorems 4 and 5), or says `not settled`. It needs numpy only; `ball.py`
is the interval arithmetic.

    python count_peaks.py        (the examples of the page, a minute)

`more_examples.py` (seconds) has the computations of Theorems 7 and 9.

`ball.py` assumes `exp`, `expm1` and `log` of numpy right to 4 units of the
last digit, and a sum of n numbers right to n units of 1.2e-16 of the sum of
their sizes.

What was tried beside it, not proofs:

- 133 random samples of 3, 6 or 12 units with mixed windows, both families:
  all were settled, and the counts were compared with a scan of 300 shapes, the
  best rate found by plain search. 132 agreed. In the other one the peak was
  between the last two shapes of the scan; the direct likelihood has it.
  Six Gompertz samples had two peaks, no Weibull had more than one.
- Not settled, of samples tried before: failures at 79.3 (no end) and 81
  (truncated at 412.9) with a unit running at 15.8, for a Gompertz: rounding is
  in the way at large b. And data that one age explains, which have no end b1.
- Evaluations of the slope: about 90 at the median, 282 at the most in these.
- Time beside `fit`, one run each. The count is plain Python with intervals,
  and nothing was done to make it fast. How often `fit` evaluates the
  likelihood was not counted.

  | failures, truncated at 200 | family | evaluations | count | fit |
  |---|---|---|---|---|
  | 8 (the example) | Gompertz | 367 | 9.2 s | 0.15 s |
  | 8 (the example) | Weibull | 66 | 1.8 s | 0.02 s |
  | 1,000 | Gompertz | 237 | 12.7 s | 0.16 s |
  | 1,000 | Weibull | 67 | 4.0 s | 0.14 s |

The integral of Theorem 6, by plain numbers on 40,000 shapes, is 3.000 for the
example with two peaks (two peaks and a pass).

## The ceiling (`ceiling.py`, Theorems 10 and 11)

Proves that no Weibull is more than 1e-6 above the best point found, without
counting peaks. Any rows in any windows. `Rows.on_curve(start, end, tl, tr, n, signs)` takes the
ages of a Gumbel, minus those of a GumbelLEV with starts and ends exchanged, or
(`signs=True`) those of a Gompertz. `python ceiling.py` runs the three-peak
sample and the data of Theorem 8 for K = 3, 5, 7 (a quarter of a minute).

- `Stretch`: the log of the hazard over a stretch of age, and its slope in the
  shape. `Rows.terms`: value, slope in the rate, slope along the line.
  `Rows.ceiling`: Theorem 10. `bottom`, `beyond`: Theorem 11. `prove`: the walk.
- `plain`, `ridge`, `small` and `best_found` are plain numbers. They choose where
  to look; nothing in a ceiling rests on them. The value to beat does: it is
  `plain`'s, not an enclosure.
- The likelihood is that of the log age: for failures at known ages it differs
  from the usual one by the sum of their log ages.

What was tried beside it, not proofs (random samples of 2 to 8 different rows, all kinds, mixed
windows):

- 153 samples: 120 proven. In the other 33 the best is at an edge (one time
  explains every row, or the likelihood still rises towards the shape 0), so
  there is nothing to prove.
- In all 120, asked to prove a point 0.001 lower, it did not.
- On pieces, and at both ends, no ceiling was below a plain value in it.
- Pieces: 217 to 257 at the median, 2,226 at the most.

The same for the Gumbel, the GumbelLEV and the Gompertz: 113 samples, 78 proven,
78 not proven 0.001 lower, no ceiling below a plain value. One sample (a
GumbelLEV whose best has a rate of growth 100 times the spread of the ages) was
left at the limit of 6,000 pieces.

It is slow with many different rows: 100 units with an age each took 26 s
(2,552 pieces), and 1,000 were not done in a minute. Nothing was done to group
rows or to make the arithmetic fast.

Two samples with an ordinary best, found by the reader, are hard for it, as the
ceiling is loose where the best rate goes to 0: 25,630 pieces for one, and not
done with 200,000 for the other. Theorem 10b is the way out; this script does
not use it.

## The Normal and the LogNormal (`normal_ceiling.py`, Theorems 13 to 15)

`Rows(a, e, l, r, n)` takes the ages (their logs for a LogNormal), with -inf and
inf. Plain numbers with a margin, not intervals; needs scipy for `log_ndtr` and
`erfcx`. `ceiling` is Theorem 13 for one mean, `narrow` 14, `wide` 15.

What was tried beside it, not proofs: about 120 random samples of 2 to 8 rows of
all kinds. No ceiling (pieces and both ends) was below a plain value, none of
the fits proven was proven 0.001 lower, and none was below the highest value of
a scan. In the final version all that were not proven have a better value
towards an edge. The data of Theorem 8 for K = 3 take 13 s, those for K = 5 were
stopped after six minutes of processor time.
