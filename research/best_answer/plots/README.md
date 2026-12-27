# Probability plots: the line and the truth

Theorems 27 to 31 and Lemma D of `docs/proofs/other_measures.rst`. Nothing in
the proofs rests on these scripts; they looked for mistakes, and for what the
package does with data that the theorems leave out.

- `check_theorems.py`: Lemma D on 3,000 samples and ten rules (the least kappa
  met is 0.368 for Nelson-Aalen, as the proof has it), the change of place and
  scale (Theorem 27), r squared (28), samples of up to a million units with
  random censoring (29), and one peak or none on three ages against a scan of
  the offsets (30): no disagreement in 1,806.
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

So two things in the package can be made exact:

1. **Draw by the units on test.** From one failure to the next let the
   cumulative hazard grow by an exponential number over the units still on
   test. For complete and type II samples that is the law of now. For
   progressive type II it is exact, where now it is not.
2. **`on_d_is_0=True`** plots the units still running at the ages at which they
   were taken off. The simulation has to plot them there too, which it can
   where that is the age of a failure. Else refuse.
