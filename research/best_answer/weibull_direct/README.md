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

- `product.py` (Theorems 6 and 7), at 50 digits, 500 samples of 3 to 120 units
  and four hard ones. From the grid the largest errors on any sample are 9e-6,
  1e-11 and 4e-23 after one, two and three factors of Newton's, and 2e-8 and
  7e-25 after one and two of Halley's; the proof has 7e-4, 6e-6, 4e-10 and
  2e-3, 2e-5. With two ends, from the plain start to 1e-25: at most 6 looks
  with Newton's factors and 4 with Halley's, and on the hard ones:

  | failures (one early, the others at 1, one late) | Newton | Halley |
  |---|---|---|
  | 10,000: e^-10 and e^0.1 (without ends: never) | 11 | 7 |
  | 400: e^-1 and e^0.05 (without ends: Newton never) | 10 | 6 |
  | 1,000,000: e^-100 and e^0.01 | 12 | 9 |
  | 100,000,000: e^-300 and e^1 | 3 | 2 |

Theorem 5 (from any place, with the map) was not tried here. The reader of the
page tried it: it is slow, and with a too small `a` it goes wrong.

Time, one run each in numpy, microseconds:

| failures | Theorem 3 | Newton from 1.28 / sd (steps) | one exponential for each age |
|---|---|---|---|
| 10 | 70 | 38 (6) | 0.5 |
| 100 | 148 | 47 (5) | 0.5 |
| 1,000 | 301 | 121 (4) | 2.7 |
| 100,000 | 10,466 | 2,700 (4) | 97 |

So it is two to four times slower than Newton's steps. An exponential is cheap
in numpy, and a pass over the data for a sum costs about as much.
