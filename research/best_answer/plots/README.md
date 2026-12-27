# Probability plots: the line and the truth

Theorems 27 to 33 and Lemma D of `docs/proofs/other_measures.rst`. Nothing in
the proofs rests on these scripts; they looked for mistakes, and for what the
package does with data that the theorems leave out.

- `check_theorems.py`: Lemma D on 3,000 samples and ten rules (the least kappa
  met is 0.368 for Nelson-Aalen, as the proof has it), the change of place and
  scale (Theorem 27), r squared (28), samples of up to a million units with
  random censoring (29), and one peak or none on three ages against a scan of
  the offsets (30): no disagreement in 1,806.
  For least squares (32, 33): 60 pairs of type II samples, moved and
  stretched, give matched fits to 2.4e-5, the search's own tolerance, all
  proven the best; and samples of up to 10,000 units with random censoring.
- `pivot_checks.py`: coverage of the 90% pivotal interval for a Weibull shape,
  4,000 samples of 10 units each (less where fewer than two failed). The
  standard error is 0.005.

| data | coverage |
|---|---|
| complete | 0.895 |
| complete, x on y, Benard | 0.898 |
| type II, 5 of 10 | 0.893 |
| type II, `on_d_is_0=True` | **0.457** |
| type I at the median | 0.887 |
| type I at the 25% point | 0.890 |
| progressive type II: 2 taken away after each of 3 failures | **0.757** |
| the same, x on y, Benard | **0.712** |
| the same, drawn by the units on test | 0.898 |
| complete, drawn by the units on test | 0.893 |
| rounded up to tenths of the scale | 0.932 |

With units still running at random ages (about half; 1,980 samples, 1,999
simulated fits for each pattern) it was 0.876, and 0.903 drawn by the units on
test.

Of the two in bold:

1. **`on_d_is_0=True`** (#2406) plotted the units still running at the ages at
   which they would have failed. Mended after 0.36: units taken off at one age
   are simulated at one age, that of the last failure there, or the first of
   their own ranks. Then: type II 0.893 (Nelson-Aalen) and 0.894 (Blom), type I at the
   median 0.886 and 0.886, at the 25% point 0.887 and 0.889. Putting those of type I
   at the age of the failure before them was less even: 0.877 to 0.910.
2. **Units taken away between failures**, not changed. From one failure to the
   next the cumulative hazard could grow by an exponential number over the
   units still on test. For complete and type II samples that is the law of
   now. For progressive type II it is exact, where now it is not: 0.76 to 0.90,
   and 0.71 to about 0.90 for x on y, where the exactness is by Theorem 27 and
   only y on x was run. With units running at random ages 0.876 to 0.903.

   The guide calls the bounds approximate there, and follows the handbook and
   R's `WeibullR` on purpose: both hold the ranks of the failures among all
   units fixed. The fitted lines would agree with `WeibullR` as before. Its
   `pivotal-rr` bounds are made in another way and already differ from ours; with
   units taken away between failures they would then differ in the simulated
   samples as well. For complete and type II data nothing would change but the
   last digits, as other random numbers are drawn.
