# Which fits say "no finite maximum" without a proof

`states.py` fits 300 samples a family (seeds `[20261240, i]`, fixed first), at
7c7baa5f. Counts are of samples.

| State | maximum_exists | GeneralizedGamma | ExpoWeibull |
|---|---|---|---|
| refused | False | 110 | 35 |
| verified | True | 59 | 0 |
| not proven | True | 86 | 152 |
| not proven | None | 0 | 1 |
| local maximum (the peak is kept) | False | 30 | 32 |
| local maximum | None | 1 | 2 |
| local maximum | True | 0 | 1 |
| **no finite maximum** | **None** | **14** | **58** |
| unverified | None | 0 | 17 |
| unverified | True | 0 | 2 |

No fit says "no finite maximum" where a maximum is proven to exist.

The samples `i` in the bold row, for the question whether their label should
change:

- GeneralizedGamma: 51, 109, 121, 123, 125, 133, 135, 206, 208, 211, 268, 272,
  277, 278
- ExpoWeibull: 20, 22, 38, 44, 45, 48, 49, 51, 55, 65, 66, 67, 68, 97, 109, 118,
  119, 120, 121, 123, 125, 132, 133, 135, 139, 140, 142, 176, 186, 188, 191,
  192, 193, 198, 200, 205, 206, 207, 208, 211, 212, 213, 214, 234, 258, 259,
  262, 266, 268, 272, 273, 276, 277, 278, 282, 284, 285, 286

## A GeneralizedF beside a power law that is cut off

On the 16 lives of `test_the_bound_on_sigma_there` the likelihood rises as
sigma falls to 0 and Q runs off with sigma Q held (2.413), and where a fit
stops is up to the rounding (Q of 2,293 to 67,254 seen). With the fit put on
that ridge at a P of 0.095, the public bounds are right at a Q from 60 to
70,000. From 100,000 or 1,000,000 the upper bound on sigma is infinity for
0.89028: too wide, and no fit was seen to stop there.
