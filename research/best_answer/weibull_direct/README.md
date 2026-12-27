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

## Late entry (`weibull_direct_late.rst`)

`late.py`: the bounds of Lemma 1 and Theorems 2 to 4 on 4,400 samples (entry
for none, some and all). The third slope was at most 0.71 of its bound, q after
a step 0.22 q^2 where the proof has 0.73, and the looks half their bound.

`one_rule.py`: looks to |b F| <= 1e-12 from the plain start, on data without
late entry, 400 samples of each of 21 kinds, and four hard ones:

| | Theorem 4 | Theorem 5 | product with Halley's factors |
|---|---|---|---|
| median, by kind | 3 to 9 | 3 to 4 | 1 to 4 |
| most, ordinary kinds | 16 | 6 | 6 |
| few failed, up to a million running | 14 | 9 | 10 |
| 10,000 / 400 / 1,000,000 with one early and one late | 12 / 9 / 22 | 7 / 5 / 9 | 7 / 5 / 9 |

The rule of Theorem 5 took at most three looks more than the product on any one
sample, and mostly none. With late entry (3,500 samples, some or all late, or
none) it took 3 to 4 in the median and 6 at most.
With one or two units from the start and up to 1e7 late (400 samples) it took 5 in
the median and 10 at most, and the rule of Theorem 4 9 and 15; the reader of the
page had up to 26 with that one, to q <= 1/4, from the ends as well.

## Any rows and windows (`weibull_direct_any.rst`)

`any_rows.py`: the constants 0.42 and 0.43, third slopes against their bound on
400 random sets of rows (at most 0.48 of it), and how near a place has to be on
the three-peak data and where two peaks nearly meet.

## Other laws, zeros, a limited share (`weibull_direct_late.rst`, Theorems 6 to 9)

`other_laws.py`, against the package's own fits: the Gompertz shape with late
entry (40 samples) to 8e-7 of itself and the right sign each time; CoxLewis,
GoelOkumoto, YamadaDelayedS and RayleighDefects (one system, 30 samples each) to
the tolerance of their searches; ExponentialPH with one covariate to 4e-6; zeros
beside a Weibull to 2e-6. The condition of Theorem 8 for a Weibull told
rightly on 226 samples whether anything beats the plain fit, by searches from
nine starts. That was luck: `second_peak.py` has samples where it is wrong.

`second_peak.py`: a Weibull with a limited share and all running units at one
age can have the plain fit as a peak and a better one with p < 1 (11 failures at
90, one at 39, 100 running at 100). It needs one failure or a few far below the
others. The package finds the better one on the five samples tried. Among 20,000
random samples at each of 47 shares failed, two peaks in up to 0.7 % of them, up
to r/N = 0.90; never two with p < 1.
