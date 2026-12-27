# The Weibull shape without a search

For `docs/proofs/weibull_direct_looks.rst`. Nothing in the proofs rests on
these scripts. Both draw ten kinds of samples (Weibull, lognormal, two groups,
one failure 1,000 times later or 1e12 times earlier, all but one at one age),
with failures alone and with units still running, 3 to 3,000 units each.

- `direct.py` (Theorem 3): one exponential for each age, a number of passes
  known beforehand. 20,000 samples: the largest error is 9e-16 of the shape,
  where the page has 9e-16 N / r and says nothing of rounding.
- `series.py` (Theorem 4): the sum, 6,000 samples. The largest errors on any
  sample are 2e-4 after one term, 3e-6 after two, 7e-8 after three, 4e-11 after
  five and rounding after eight. X / R was 0.181 at most, where the proof has
  0.19, and M_2 0.990 at least, where it has 0.91.

Theorem 5 (from any place, with the map) was not tried here.

Time, one run each in numpy, microseconds:

| failures | Theorem 3 | Newton from 1.28 / sd (steps) | one exponential for each age |
|---|---|---|---|
| 10 | 70 | 38 (6) | 0.5 |
| 100 | 148 | 47 (5) | 0.5 |
| 1,000 | 301 | 121 (4) | 2.7 |
| 100,000 | 10,466 | 2,700 (4) | 97 |

So it is two to four times slower than Newton's steps. An exponential is cheap
in numpy, and a pass over the data for a sum costs about as much.
