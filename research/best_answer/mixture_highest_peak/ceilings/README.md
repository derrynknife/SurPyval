# One ceiling for many mixtures at once: trials

Floating point, with the change over a cell taken from a few points of it: nothing here is a proof, and nothing is part of the package. Failures at known ages only, two Weibulls, shapes 0.2 to 15, the smaller group at least 5%.

For any positive numbers `h` at the failures, `sum log(g / h) <= n log(mean(g / h))`. For a mixture `g` the mean on the right is the same mixture of `D(part) = mean(part / h)`. So a table over one part (two unknowns) bounds every pair of parts. `h` is the best mixture of a pair that is still open. What no ceiling rules out is tested for a flat point (interval Newton in all five numbers): none in the box, or at most one.

| Script | What it does |
| --- | --- |
| `ceilings.py SEED SIZES SECONDS DELTA` | The method. It lists every peak within `DELTA` of the best |
| `mixcert_run5.py SEED SECONDS DELTA` | Many samples, beside the peaks that climbs know |
| `mixold.py SEED SECONDS` | `../trial/bb.c` on the same samples with the same limits (build it as `oldbb/bb.so`) |
| `mixhard.py SEED WHICH` | The method on the samples that `bb.c` left open |
| `mixcurve.py SEED SECONDS` | Following flat points over the share, from a share of 0. It does not work: 1 of 24 known peaks |

Results (1 Jan 2027, seeds 11 and 12, 43 samples of 15 to 100 failures, a busy machine):

- `bb.c`, none higher by 0.1: 37 of 43 settled, half in 0.1 s, the slowest in 1.1 s. Six ran out of boxes.
- `ceilings.py` on those six, no other peak as high: all six, in 1.3 to 20 s.
- `ceilings.py` with `DELTA` 3, nine samples: six settled, and every peak within 3 that the climbs knew was listed, with one that they did not know. Three were not done, two of them cut short at about 5 s. In the third, one Weibull is itself about 3 below the best, where every share is a flat point.
